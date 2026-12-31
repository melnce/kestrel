//! Honesty: a card is unsupported unless every key and value in its JSON is
//! something this engine actually executes. Serde would otherwise drop fields
//! (`if`, `firstOnly`, …) and the card would look supported while doing the
//! wrong thing.

use serde_json::{Map, Value};

/// First construct in `item` (a card or location object) the engine does not run.
pub fn unhandled(item: &Value) -> Option<String> {
    let obj = item.as_object()?;
    if obj.contains_key("kind") {
        walk_obj(obj, CARD_KEYS, "card")
    } else {
        walk_obj(obj, LOC_KEYS, "location")
    }
}

const CARD_KEYS: &[&str] = &[
    "id", "name", "kind", "token", "legendary", "cost", "power", "health", "alignment", "text", "traits",
    "abilities", "gameStart", "spell", "uncastable", "moveEachRound", "gameId", "patch",
];
const LOC_KEYS: &[&str] = &["id", "name", "text", "rarity", "inRankedPool", "abilities", "patch"];
const TRAIT_KEYS: &[&str] = &[
    "firstStrike", "doubleAttack", "trample", "deathtouch", "defender", "shield", "rebirth", "movable", "stun",
    "snipe", "temporary",
];
const FILTER_KEYS: &[&str] = &[
    "alignment", "kind", "costMin", "costMax", "costParity", "powerMin", "damaged", "undamaged", "noAbilities",
    "other", "name", "movedThisRound", "playedThisRound", "changedLocation", "legendary", "hasTrait",
    "lacksTrait",
];
const SEL_KEYS: &[&str] = &["pick", "side", "of", "zone", "zones", "scope", "atRef", "filter", "count", "by", "ref", "as"];
const ABILITY_KEYS: &[&str] = &["on", "do", "if", "zone", "firstOnly", "oncePerRound", "printed", "static"];
const WHERE_KEYS: &[&str] = &["space", "location", "side"];

fn walk_obj(obj: &Map<String, Value>, allowed: &[&str], ctx: &str) -> Option<String> {
    for k in obj.keys() {
        if !allowed.contains(&k.as_str()) {
            return Some(format!("field:{k}"));
        }
    }
    if ctx == "card" {
        if let Some(t) = obj.get("traits") {
            if let Some(r) = walk_traits(t) {
                return Some(r);
            }
        }
        if let Some(a) = obj.get("abilities") {
            if let Some(r) = walk_abilities(a, false) {
                return Some(r);
            }
        }
        for body in ["spell", "gameStart"] {
            if let Some(b) = obj.get(body) {
                if let Some(r) = walk_body(b) {
                    return Some(r);
                }
            }
        }
        if obj.get("uncastable").and_then(|v| v.as_bool()) == Some(true) && obj.contains_key("spell") {
            return Some("uncastable+spell".into());
        }
    }
    if ctx == "location" {
        if let Some(a) = obj.get("abilities") {
            if let Some(r) = walk_abilities(a, true) {
                return Some(r);
            }
        }
    }
    None
}

fn walk_traits(v: &Value) -> Option<String> {
    let obj = v.as_object()?;
    for k in obj.keys() {
        if !TRAIT_KEYS.contains(&k.as_str()) {
            return Some(format!("trait:{k}"));
        }
    }
    None
}

fn walk_abilities(v: &Value, on_location: bool) -> Option<String> {
    let arr = v.as_array()?;
    for a in arr {
        if let Some(r) = walk_ability(a, on_location) {
            return Some(r);
        }
    }
    None
}

fn walk_ability(v: &Value, on_location: bool) -> Option<String> {
    let obj = v.as_object()?;
    for k in obj.keys() {
        if !ABILITY_KEYS.contains(&k.as_str()) {
            return Some(format!("field:{k}"));
        }
    }
    if let Some(on) = obj.get("on") {
        if let Some(r) = walk_trigger(on, on_location) {
            return Some(r);
        }
    }
    if let Some(d) = obj.get("do") {
        if let Some(r) = walk_effects(d) {
            return Some(r);
        }
    }
    if let Some(c) = obj.get("if") {
        if let Some(r) = walk_cond(c) {
            return Some(r);
        }
    }
    if let Some(z) = obj.get("zone") {
        match z.as_str() {
            Some("field" | "hand" | "graveyard" | "deck") => {}
            Some(z) => return Some(format!("zone:{z}")),
            None => return Some("zone".into()),
        }
    }
    if let Some(s) = obj.get("static") {
        if let Some(r) = walk_mod(s, on_location) {
            return Some(r);
        }
    }
    None
}

fn walk_body(v: &Value) -> Option<String> {
    let obj = v.as_object()?;
    for k in obj.keys() {
        if !["do", "printed"].contains(&k.as_str()) {
            return Some(format!("field:{k}"));
        }
    }
    obj.get("do").and_then(walk_effects)
}

fn walk_trigger(v: &Value, on_location: bool) -> Option<String> {
    let obj = v.as_object()?;
    let ev = match obj.get("event").and_then(|e| e.as_str()) {
        Some(e) => e,
        None => return Some("trigger".into()),
    };
    const SIMPLE: &[&str] = &[
        "reveal",
        "death",
        "discarded",
        "damaged",
        "kill",
        "attack",
        "damagesBarrier",
        "beforeCombat",
        "afterCombat",
        "roundStart",
        "enterFromGraveyard",
        "deathOrDiscarded",
        "wouldBeDrawn",
    ];
    const SUBJ: &[&str] = &[
        "played",
        "spellPlayed",
        "discard",
        "entersHand",
        "entersPlay",
        "summoned",
        "barrierDamaged",
        "healed",
        "firstDiscardEachRound",
        "filled",
        "survivedDamage",
        "moved",
        "returnedToHand",
    ];
    let allowed_keys: &[&str] = if SIMPLE.contains(&ev) {
        &["event"]
    } else if SUBJ.contains(&ev) {
        &["event", "side", "scope", "filter", "player"]
    } else if ev == "atRound" {
        &["event", "round"]
    } else {
        return Some(format!("event:{ev}"));
    };
    for k in obj.keys() {
        if !allowed_keys.contains(&k.as_str()) {
            return Some(format!("field:{k}"));
        }
    }
    if let Some(f) = obj.get("filter") {
        if let Some(r) = walk_filter(f) {
            return Some(r);
        }
    }
    if let Some(p) = obj.get("player") {
        match p.as_str() {
            Some("self" | "opponent" | "both") => {}
            Some(p) => return Some(format!("player:{p}")),
            None => return Some("player".into()),
        }
    }
    if ev == "atRound" && obj.get("round").and_then(|r| r.as_u64()).is_none() {
        return Some("event:atRound".into());
    }
    // Honesty: the event must actually fire for this owner type, not merely parse.
    const LOC_FIRED: &[&str] = &[
        "reveal",
        "atRound",
        "roundStart",
        "played",
        "spellPlayed",
        "filled",
        "beforeCombat",
        "afterCombat",
        "survivedDamage",
        "damaged",
        "death",
        "kill",
        "healed",
        "moved",
        "entersPlay",
        "summoned",
        "attack",
        "damagesBarrier",
        "enterFromGraveyard",
        "barrierDamaged",
        "returnedToHand",
    ];
    const CARD_FIRED: &[&str] = &[
        "reveal",
        "death",
        "discarded",
        "survivedDamage",
        "damaged",
        "kill",
        "attack",
        "damagesBarrier",
        "beforeCombat",
        "afterCombat",
        "roundStart",
        "enterFromGraveyard",
        "moved",
        "deathOrDiscarded",
        "wouldBeDrawn",
        "played",
        "spellPlayed",
        "discard",
        "entersHand",
        "entersPlay",
        "barrierDamaged",
        "healed",
        "firstDiscardEachRound",
        "returnedToHand",
    ];
    let fired = if on_location { LOC_FIRED } else { CARD_FIRED };
    if !fired.contains(&ev) {
        return Some(format!("unfired:{ev}"));
    }
    None
}

fn walk_filter(v: &Value) -> Option<String> {
    let obj = v.as_object()?;
    for k in obj.keys() {
        if !FILTER_KEYS.contains(&k.as_str()) {
            return Some(format!("filter.{k}"));
        }
    }
    if let Some(k) = obj.get("kind").and_then(|x| x.as_str()) {
        if !["unit", "spell", "character", "card"].contains(&k) {
            return Some(format!("filter.kind:{k}"));
        }
    }
    if let Some(p) = obj.get("costParity").and_then(|x| x.as_str()) {
        if p != "even" && p != "odd" {
            return Some(format!("filter.costParity:{p}"));
        }
    }
    if let Some(t) = obj.get("hasTrait").and_then(|x| x.as_str()) {
        if !TRAIT_KEYS.contains(&t) {
            return Some(format!("filter.hasTrait:{t}"));
        }
    }
    if let Some(t) = obj.get("lacksTrait").and_then(|x| x.as_str()) {
        if !TRAIT_KEYS.contains(&t) {
            return Some(format!("filter.lacksTrait:{t}"));
        }
    }
    None
}

fn walk_sel(v: &Value) -> Option<String> {
    let obj = v.as_object()?;
    for k in obj.keys() {
        if !SEL_KEYS.contains(&k.as_str()) {
            return Some(format!("field:{k}"));
        }
    }
    match obj.get("pick").and_then(|p| p.as_str()) {
        Some(
            "self" | "across" | "chosen" | "random" | "all" | "lowest" | "highest" | "bound" | "eventSubject"
            | "leftmost" | "rightmost" | "top" | "allExceptHighest",
        ) => {}
        Some(p) => return Some(format!("pick:{p}")),
        None => return Some("selector".into()),
    }
    if let Some(z) = obj.get("zone").and_then(|z| z.as_str()) {
        if !["field", "hand", "deck", "graveyard"].contains(&z) {
            return Some(format!("zone:{z}"));
        }
    }
    if let Some(zs) = obj.get("zones") {
        let Some(arr) = zs.as_array() else { return Some("zones".into()) };
        for z in arr {
            match z.as_str() {
                Some("field" | "hand" | "deck" | "graveyard") => {}
                Some(z) => return Some(format!("zone:{z}")),
                None => return Some("zones".into()),
            }
        }
    }
    if let Some(b) = obj.get("by").and_then(|b| b.as_str()) {
        if !["power", "health", "cost"].contains(&b) {
            return Some(format!("by:{b}"));
        }
    }
    if let Some(o) = obj.get("of").and_then(|o| o.as_str()) {
        if !["character", "barrier", "characterOrBarrier", "space", "card", "location"].contains(&o) {
            return Some(format!("of:{o}"));
        }
    }
    obj.get("filter").and_then(walk_filter)
}

fn walk_amount(v: &Value) -> Option<String> {
    if v.is_number() {
        return None;
    }
    let obj = v.as_object()?;
    if obj.contains_key("stat") {
        for k in obj.keys() {
            if !["stat", "of"].contains(&k.as_str()) {
                return Some(format!("field:{k}"));
            }
        }
        return obj.get("of").and_then(walk_sel);
    }
    if obj.contains_key("count") {
        for k in obj.keys() {
            if !["count", "times"].contains(&k.as_str()) {
                return Some(format!("field:{k}"));
            }
        }
        return obj.get("count").and_then(walk_sel);
    }
    if let Some(c) = obj.get("counter").and_then(|c| c.as_str()) {
        if !["alliesMovedThisGame", "timesDiscardedThisGame", "returnedToHandThisGame"].contains(&c) {
            return Some(format!("counter:{c}"));
        }
        return None;
    }
    if obj.contains_key("event") {
        return Some("amount:event".into());
    }
    Some("amount".into())
}

fn walk_where(v: &Value) -> Option<String> {
    let obj = v.as_object()?;
    for k in obj.keys() {
        if !WHERE_KEYS.contains(&k.as_str()) {
            return Some(format!("field:{k}"));
        }
    }
    match obj.get("space").and_then(|s| s.as_str()) {
        Some("this" | "random" | "each" | "fill" | "chosen" | "previous") => {}
        Some(s) => return Some(format!("where.space:{s}")),
        None => return Some("where".into()),
    }
    if let Some(l) = obj.get("location").and_then(|l| l.as_str()) {
        if !["here", "other", "eachOther", "random", "anotherRandom", "each"].contains(&l) {
            return Some(format!("where.location:{l}"));
        }
    }
    None
}

fn walk_cond(v: &Value) -> Option<String> {
    let obj = v.as_object()?;
    match obj.get("is").and_then(|i| i.as_str()) {
        Some("onMiddleSpace" | "winningHere" | "losingHere" | "anyMovedThisRound" | "enemyPlayedHereThisRound" | "enemyPlayedHerePresent" | "inHand" | "targetSurvived") => {
            for k in obj.keys() {
                if k != "is" {
                    return Some(format!("field:{k}"));
                }
            }
            None
        }
        Some("exists") => {
            for k in obj.keys() {
                if !["is", "what"].contains(&k.as_str()) {
                    return Some(format!("field:{k}"));
                }
            }
            obj.get("what").and_then(walk_sel)
        }
        Some("boundMatches") => {
            for k in obj.keys() {
                if !["is", "ref", "filter"].contains(&k.as_str()) {
                    return Some(format!("field:{k}"));
                }
            }
            obj.get("filter").and_then(walk_filter)
        }
        Some("notInHand") => {
            for k in obj.keys() {
                if !["is", "card"].contains(&k.as_str()) {
                    return Some(format!("field:{k}"));
                }
            }
            None
        }
        Some("didNotPlayHereThisRound") => {
            for k in obj.keys() {
                if !["is", "player"].contains(&k.as_str()) {
                    return Some(format!("field:{k}"));
                }
            }
            if let Some(p) = obj.get("player").and_then(|p| p.as_str()) {
                if !["self", "opponent", "both"].contains(&p) {
                    return Some(format!("player:{p}"));
                }
            }
            None
        }
        Some(i) => Some(format!("is:{i}")),
        None => Some("condition".into()),
    }
}

fn walk_mod(v: &Value, on_location: bool) -> Option<String> {
    let obj = v.as_object()?;
    let m = match obj.get("mod").and_then(|m| m.as_str()) {
        Some(m) => m,
        None => return Some("modifier".into()),
    };
    let ok = match m {
        "keepMana" if on_location => ["mod"].as_slice(),
        "barrierRespawn" if on_location => ["mod", "health"].as_slice(),
        "damageMultiplier" => ["mod", "factor", "from", "scope"].as_slice(),
        "redirectBarrierDamage" if !on_location => ["mod", "from"].as_slice(),
        "cost" => ["mod", "cards", "delta", "setTo", "player", "round", "thisRound"].as_slice(),
        "traits" => ["mod", "target", "traits"].as_slice(),
        "stats" => ["mod", "target", "power", "health", "powerAmount", "healthAmount", "powerEqualsHealth"].as_slice(),
        "suppress" => ["mod", "abilities", "scope"].as_slice(),
        "repeatAbilities" => ["mod", "abilities", "scope"].as_slice(),
        "healBecomesDamage" => ["mod", "side"].as_slice(),
        "removeAbilities" => ["mod", "scope"].as_slice(),
        "acrossHasTraits" => ["mod", "traits"].as_slice(),
        "repeatFirstSpellEachRound" => ["mod"].as_slice(),
        "preventDamage" if !on_location => ["mod", "from", "filter"].as_slice(),
        other => return Some(format!("mod:{other}")),
    };
    for k in obj.keys() {
        if !ok.contains(&k.as_str()) {
            return Some(format!("field:{k}"));
        }
    }
    if m == "redirectBarrierDamage" {
        match obj.get("from").and_then(|f| f.as_str()) {
            Some("spellOrAbility") | None => {}
            Some(f) => return Some(format!("mod.from:{f}")),
        }
    }
    if m == "damageMultiplier" {
        if obj.get("factor").and_then(|f| f.as_i64()).is_none() {
            return Some("mod:damageMultiplier".into());
        }
        if let Some(f) = obj.get("from").and_then(|f| f.as_str()) {
            if !["ally", "enemy", "any"].contains(&f) {
                return Some(format!("mod.from:{f}"));
            }
        }
        if let Some(s) = obj.get("scope").and_then(|s| s.as_str()) {
            if !["here", "otherLocations", "everywhere"].contains(&s) {
                return Some(format!("mod.scope:{s}"));
            }
        }
    }
    if m == "cost" {
        if let Some(r) = obj.get("cards").and_then(walk_filter) {
            return Some(r);
        }
        if let Some(p) = obj.get("player").and_then(|p| p.as_str()) {
            if !["self", "opponent", "both"].contains(&p) {
                return Some(format!("player:{p}"));
            }
        }
    }
    if m == "traits" || m == "stats" {
        if let Some(t) = obj.get("target") {
            if let Some(r) = walk_sel(t) {
                return Some(r);
            }
        } else {
            return Some(format!("mod:{m}"));
        }
    }
    if m == "stats" {
        for k in ["powerAmount", "healthAmount"] {
            if let Some(a) = obj.get(k) {
                if let Some(r) = walk_amount(a) {
                    return Some(r);
                }
            }
        }
    }
    if let Some(t) = obj.get("traits") {
        if m == "traits" || m == "acrossHasTraits" {
            if let Some(r) = walk_traits(t) {
                return Some(r);
            }
        }
    } else if m == "traits" || m == "acrossHasTraits" {
        return Some(format!("mod:{m}"));
    }
    if m == "suppress" {
        let Some(arr) = obj.get("abilities").and_then(|a| a.as_array()) else {
            return Some("mod:suppress".into());
        };
        for a in arr {
            match a.as_str() {
                Some("reveal" | "death" | "rebirth" | "discard") => {}
                Some(a) => return Some(format!("mod.abilities:{a}")),
                None => return Some("mod:suppress".into()),
            }
        }
        if obj.get("scope").and_then(|s| s.as_str()).is_none() {
            return Some("mod:suppress".into());
        }
    }
    if m == "repeatAbilities" {
        match obj.get("abilities").and_then(|a| a.as_str()) {
            Some("reveal" | "death") => {}
            Some(a) => return Some(format!("mod.abilities:{a}")),
            None => return Some("mod:repeatAbilities".into()),
        }
        if obj.get("scope").and_then(|s| s.as_str()).is_none() {
            return Some("mod:repeatAbilities".into());
        }
    }
    if m == "healBecomesDamage" {
        match obj.get("side").and_then(|s| s.as_str()) {
            Some("ally" | "enemy" | "any") => {}
            Some(s) => return Some(format!("mod.side:{s}")),
            None => return Some("mod:healBecomesDamage".into()),
        }
    }
    if m == "removeAbilities" {
        match obj.get("scope").and_then(|s| s.as_str()) {
            Some("here" | "otherLocations" | "everywhere") => {}
            Some(s) => return Some(format!("mod.scope:{s}")),
            None => return Some("mod:removeAbilities".into()),
        }
    }
    None
}

fn walk_effects(v: &Value) -> Option<String> {
    let arr = v.as_array()?;
    for e in arr {
        if let Some(r) = walk_effect(e) {
            return Some(r);
        }
    }
    None
}

fn walk_effect(v: &Value) -> Option<String> {
    let obj = v.as_object()?;
    let op = match obj.get("op").and_then(|o| o.as_str()) {
        Some(o) => o,
        None => return Some("effect".into()),
    };
    // `printed` / `as` are schema-wide optionals on every effect.
    let extra: &[&str] = match op {
        "damage" => &["target", "amount", "source"],
        "destroy" => &["target", "then"],
        "heal" => &["target", "amount"],
        "buff" => &["target", "power", "health", "powerAmount", "healthAmount", "multiplyPower", "until"],
        "grant" => &["target", "traits", "until", "randomOf", "amongMissing"],
        "summon" => &["card", "copyOf", "fromGraveyard", "fromDeck", "where", "count", "traits", "base", "power", "health", "reveal"],
        "addToHand" => &["card", "random", "count", "costDelta", "traits", "fromGraveyard"],
        "draw" => &["player", "count", "from", "filter", "pick", "setCost"],
        "discard" => &["target", "player"],
        "move" => &["target", "to", "includeFaceDown"],
        "returnToHand" => &["target", "andAcross"],
        "mana" => &["amount", "when", "player"],
        "choose" => &["options"],
        "if" => &["cond", "then", "else"],
        "emblem" => &["ability", "until"],
        "delayed" => &["at", "do"],
        "transform" => &["target", "into", "copyOf"],
        "chance" => &["percent", "do"],
        "destroyDeck" => &["player"],
        "ruinLocation" => &["target"],
        "removeAbilities" => &["target"],
        "repeat" => &["what"],
        "shuffleIntoDeck" => &["card", "count", "player"],
        "cast" => &["card"],
        other => return Some(format!("op:{other}")),
    };
    for k in obj.keys() {
        if k == "op" || k == "printed" || k == "as" || extra.contains(&k.as_str()) {
            continue;
        }
        return Some(format!("field:{k}"));
    }
    if op == "summon"
        && !obj.contains_key("card")
        && !obj.contains_key("copyOf")
        && !obj.contains_key("fromGraveyard")
        && !obj.contains_key("fromDeck")
    {
        return Some("summon without card".into());
    }
    if op == "addToHand"
        && !obj.contains_key("card")
        && !obj.contains_key("random")
        && !obj.contains_key("fromGraveyard")
    {
        return Some("addToHand without card".into());
    }
    if let Some(t) = obj.get("target") {
        if let Some(r) = walk_sel(t) {
            return Some(r);
        }
    }
    if let Some(s) = obj.get("source") {
        if let Some(r) = walk_sel(s) {
            return Some(r);
        }
    }
    if let Some(a) = obj.get("amount") {
        if op == "heal" && a.as_str() == Some("all") {
            // ok
        } else if let Some(r) = walk_amount(a) {
            return Some(r);
        }
    }
    for k in ["powerAmount", "healthAmount"] {
        if let Some(a) = obj.get(k) {
            if let Some(r) = walk_amount(a) {
                return Some(r);
            }
        }
    }
    if let Some(t) = obj.get("until").and_then(|t| t.as_str()) {
        match (op, t) {
            ("buff" | "grant", "permanent" | "endOfRound") => {}
            ("emblem", "endOfRound" | "endOfGame") => {}
            (_, t) => return Some(format!("until:{t}")),
        }
    }
    if let Some(w) = obj.get("where") {
        if let Some(r) = walk_where(w) {
            return Some(r);
        }
    }
    if let Some(t) = obj.get("traits") {
        if let Some(r) = walk_traits(t) {
            return Some(r);
        }
    }
    if let Some(arr) = obj.get("randomOf") {
        let Some(a) = arr.as_array() else {
            return Some("randomOf".into());
        };
        for x in a {
            match x.as_str() {
                Some(k) if TRAIT_KEYS.contains(&k) => {}
                Some(k) => return Some(format!("randomOf:{k}")),
                None => return Some("randomOf".into()),
            }
        }
    }
    if let Some(r) = obj.get("random").and_then(walk_filter) {
        return Some(r);
    }
    if let Some(f) = obj.get("filter") {
        if let Some(r) = walk_filter(f) {
            return Some(r);
        }
    }
    if let Some(p) = obj.get("player").and_then(|p| p.as_str()) {
        if !["self", "opponent", "both"].contains(&p) {
            return Some(format!("player:{p}"));
        }
    }
    if let Some(f) = obj.get("from").and_then(|f| f.as_str()) {
        if op == "draw" && !["ownDeck", "opponentDeck"].contains(&f) {
            return Some(format!("draw.from:{f}"));
        }
    }
    if let Some(p) = obj.get("pick").and_then(|p| p.as_str()) {
        if op == "draw" && !["random", "highestCost"].contains(&p) {
            return Some(format!("draw.pick:{p}"));
        }
    }
    if let Some(to) = obj.get("to").and_then(|t| t.as_str()) {
        if !["chosenSpace", "randomSpaceHere", "anotherLocation", "left", "right", "anySpaceSwap", "randomSpace", "randomFreeHere"].contains(&to) {
            return Some(format!("move.to:{to}"));
        }
    }
    if let Some(at) = obj.get("at").and_then(|a| a.as_str()) {
        if op == "delayed" && at != "beforeCombatNextRound" && at != "beforeCombat" {
            return Some(format!("delayed.at:{at}"));
        }
    }
    if let Some(w) = obj.get("what").and_then(|w| w.as_str()) {
        if op == "repeat" && w != "nextSpell" {
            return Some(format!("repeat.what:{w}"));
        }
    }
    if let Some(p) = obj.get("percent") {
        if op == "chance" && p.as_u64().is_none() {
            return Some("chance.percent".into());
        }
    }
    if let Some(s) = obj.get("copyOf") {
        if let Some(r) = walk_sel(s) {
            return Some(r);
        }
    }
    if let Some(s) = obj.get("fromGraveyard") {
        if let Some(r) = walk_sel(s) {
            return Some(r);
        }
    }
    if let Some(s) = obj.get("fromDeck") {
        if let Some(r) = walk_sel(s) {
            return Some(r);
        }
    }
    if let Some(w) = obj.get("when").and_then(|w| w.as_str()) {
        if op == "mana" && !["now", "nextRound", "permanent"].contains(&w) {
            return Some(format!("mana.when:{w}"));
        }
    }
    if let Some(opts) = obj.get("options") {
        let arr = opts.as_array()?;
        for opt in arr {
            if let Some(r) = walk_effects(opt) {
                return Some(r);
            }
        }
    }
    if let Some(c) = obj.get("cond") {
        if let Some(r) = walk_cond(c) {
            return Some(r);
        }
    }
    if let Some(t) = obj.get("then") {
        if let Some(r) = walk_effects(t) {
            return Some(r);
        }
    }
    if let Some(e) = obj.get("else") {
        if let Some(r) = walk_effects(e) {
            return Some(r);
        }
    }
    if let Some(a) = obj.get("ability") {
        if let Some(r) = walk_ability(a, false) {
            return Some(r);
        }
    }
    if let Some(d) = obj.get("do") {
        if op == "delayed" || op == "chance" {
            if let Some(r) = walk_effects(d) {
                return Some(r);
            }
        }
    }
    None
}
