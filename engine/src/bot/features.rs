//! Static card/location feature vectors for encoder layout v2.
//!
//! Derived only from card/location data (never hand-written per id). Names are
//! stable; the text-token suffix is the sorted vocabulary of words that appear
//! in at least two cards or locations.

use std::collections::{BTreeMap, HashMap, HashSet};

use crate::card::{
    Ability, Alignment, Amount, Body, CardDef, Condition, Effect, Filter, HealAmount, Kind,
    LocationDef, Modifier, Pick, Scope, Selector, Side, Traits, Trigger,
};
use crate::db::{CardDb, CardId, LocId};

use super::encode::{Vocab, VOCAB_EMPTY_STR, VOCAB_UNKNOWN_STR, VOCAB_UNREVEALED_STR};

/// Trigger tags in the order they appear as `trig_*` features and as hand-synergy globals.
pub const TRIG_TAGS: &[&str] = &[
    "trig_reveal",
    "trig_cast",
    "trig_death",
    "trig_discarded",
    "trig_survived_damage",
    "trig_damaged",
    "trig_kill",
    "trig_attack",
    "trig_damages_barrier",
    "trig_before_combat",
    "trig_after_combat",
    "trig_round_start",
    "trig_enter_from_graveyard",
    "trig_moved",
    "trig_death_or_discarded",
    "trig_would_be_drawn",
    "trig_played",
    "trig_spell_played",
    "trig_discard",
    "trig_enters_hand",
    "trig_enters_play",
    "trig_barrier_damaged",
    "trig_healed",
    "trig_ally_ability",
    "trig_first_discard_each_round",
    "trig_filled",
    "trig_at_round",
    "trig_unknown",
    "trig_spell",
    "trig_game_start",
];

pub const N_TRIG: usize = TRIG_TAGS.len();

/// Board synergy trigger tags: death / reveal / moved / damaged / barrierDamaged.
pub const BOARD_TRIG_TAGS: &[&str] = &[
    "trig_death",
    "trig_reveal",
    "trig_moved",
    "trig_damaged",
    "trig_barrier_damaged",
];

pub const N_BOARD_TRIG: usize = BOARD_TRIG_TAGS.len();
pub const N_ALIGN: usize = 3;
pub const N_ENABLER: usize = 3; // discard, destroy/death, move
pub const N_KIND: usize = 2; // unit, spell

/// Extra global dense features appended in layout v2.
pub const SYNERGY_DENSE: usize = N_ALIGN
    + N_BOARD_TRIG
    + N_ALIGN
    + N_BOARD_TRIG
    + N_ENABLER
    + N_TRIG
    + N_ALIGN
    + N_KIND;

const CARD_ONLY: &[&str] = &[
    "kind_unit",
    "kind_spell",
    "legendary",
    "token",
    "uncastable",
    "cost",
    "power",
    "health",
    "align_good",
    "align_evil",
    "align_neutral",
    "trait_first_strike",
    "trait_double_attack",
    "trait_trample",
    "trait_deathtouch",
    "trait_defender",
    "trait_shield",
    "trait_rebirth",
    "trait_movable",
    "trait_stun",
    "trait_temporary",
    "trait_snipe",
];

const SHARED: &[&str] = &[
    "trig_reveal",
    "trig_cast",
    "trig_death",
    "trig_discarded",
    "trig_survived_damage",
    "trig_damaged",
    "trig_kill",
    "trig_attack",
    "trig_damages_barrier",
    "trig_before_combat",
    "trig_after_combat",
    "trig_round_start",
    "trig_enter_from_graveyard",
    "trig_moved",
    "trig_death_or_discarded",
    "trig_would_be_drawn",
    "trig_played",
    "trig_spell_played",
    "trig_discard",
    "trig_enters_hand",
    "trig_enters_play",
    "trig_barrier_damaged",
    "trig_healed",
    "trig_ally_ability",
    "trig_first_discard_each_round",
    "trig_filled",
    "trig_at_round",
    "trig_unknown",
    "trig_spell",
    "trig_game_start",
    "abil_cond",
    "abil_once_per_round",
    "abil_first_only",
    "cond_on_middle_space",
    "cond_target_survived",
    "cond_exists",
    "cond_winning_here",
    "cond_enemy_played_here",
    "cond_bound_matches",
    "cond_not_in_hand",
    "cond_in_hand",
    "cond_unknown",
    "op_damage",
    "op_damage_amt",
    "op_heal",
    "op_heal_amt",
    "op_heal_all",
    "op_buff",
    "op_buff_power",
    "op_buff_health",
    "op_buff_multiply_power",
    "op_destroy",
    "op_summon",
    "op_summon_count",
    "op_add_to_hand",
    "op_draw",
    "op_draw_count",
    "op_discard",
    "op_move",
    "op_return",
    "op_mana",
    "op_mana_amt",
    "op_grant",
    "op_stun",
    "op_emblem",
    "op_transform",
    "op_choose",
    "op_if",
    "op_delayed",
    "op_chance",
    "op_destroy_deck",
    "op_ruin_location",
    "op_remove_abilities",
    "op_repeat",
    "op_shuffle",
    "op_cast",
    "op_unknown",
    "grant_first_strike",
    "grant_double_attack",
    "grant_trample",
    "grant_deathtouch",
    "grant_defender",
    "grant_shield",
    "grant_rebirth",
    "grant_movable",
    "grant_stun",
    "grant_temporary",
    "grant_snipe",
    "tgt_self",
    "tgt_ally",
    "tgt_enemy",
    "tgt_any",
    "tgt_owner",
    "tgt_here",
    "tgt_all",
    "tgt_adjacent",
    "tgt_random",
    "tgt_chosen",
    "tgt_everywhere",
    "tgt_other_locations",
    "amt_count",
    "amt_stat",
    "amt_counter",
    "amt_event",
    "filter_align_good",
    "filter_align_evil",
    "filter_align_neutral",
    "mod_redirect",
    "mod_keep_mana",
    "mod_barrier_respawn",
    "mod_barrier_respawn_hp",
    "mod_damage_mult",
    "mod_damage_mult_factor",
    "mod_cost",
    "mod_cost_delta",
    "mod_cost_set",
    "mod_traits",
    "mod_stats",
    "mod_suppress",
    "mod_repeat_abilities",
    "mod_heal_becomes_damage",
    "mod_remove_abilities",
    "mod_across_has_traits",
    "mod_repeat_first_spell",
    "mod_unknown",
];

/// Named feature lists for the current card db (structured + text tokens).
#[derive(Clone, Debug)]
pub struct FeatureLayout {
    pub card_names: Vec<String>,
    pub loc_names: Vec<String>,
    card_index: HashMap<String, usize>,
    loc_index: HashMap<String, usize>,
    pub text_words: Vec<String>,
}

impl FeatureLayout {
    pub fn from_db(db: &CardDb) -> Self {
        let text_words = text_vocab(db);
        let mut card_names: Vec<String> = CARD_ONLY.iter().map(|s| (*s).to_string()).collect();
        card_names.extend(SHARED.iter().map(|s| (*s).to_string()));
        card_names.extend(text_words.iter().map(|w| format!("text_{w}")));
        let mut loc_names: Vec<String> = SHARED.iter().map(|s| (*s).to_string()).collect();
        loc_names.extend(text_words.iter().map(|w| format!("text_{w}")));
        let card_index = index_of(&card_names);
        let loc_index = index_of(&loc_names);
        FeatureLayout {
            card_names,
            loc_names,
            card_index,
            loc_index,
            text_words,
        }
    }

    pub fn f_card(&self) -> usize {
        self.card_names.len()
    }

    pub fn f_loc(&self) -> usize {
        self.loc_names.len()
    }

    pub fn encode_card(&self, card: &CardDef) -> Vec<f32> {
        let mut acc = Acc::new(&self.card_names, &self.card_index);
        fill_card_identity(&mut acc, card);
        fill_abilities(&mut acc, &card.abilities);
        if let Some(body) = &card.spell {
            acc.one("trig_spell");
            fill_body(&mut acc, body);
        }
        if let Some(body) = &card.game_start {
            acc.one("trig_game_start");
            fill_body(&mut acc, body);
        }
        fill_text(&mut acc, &card_text(card), &self.text_words);
        acc.val
    }

    pub fn encode_loc(&self, loc: &LocationDef) -> Vec<f32> {
        let mut acc = Acc::new(&self.loc_names, &self.loc_index);
        fill_abilities(&mut acc, &loc.abilities);
        fill_text(&mut acc, &loc_text(loc), &self.text_words);
        acc.val
    }
}

/// All feature names (card names, then loc names) — structured lists plus text tokens.
pub fn feature_names(db: &CardDb) -> FeatureLayout {
    FeatureLayout::from_db(db)
}

pub fn card_features(db: &CardDb, card: CardId) -> Vec<f32> {
    FeatureLayout::from_db(db).encode_card(db.card(card))
}

pub fn location_features(db: &CardDb, loc: LocId) -> Vec<f32> {
    FeatureLayout::from_db(db).encode_loc(db.location(loc))
}

/// Row-major `[vocab, F_card]` and `[vocab, F_loc]`; non-cards / non-locations are zero rows.
pub fn vocab_feature_matrices(
    db: &CardDb,
    vocab: &Vocab,
) -> (FeatureLayout, Vec<f32>, Vec<f32>) {
    let layout = FeatureLayout::from_db(db);
    let v = vocab.len();
    let mut card_mat = vec![0.0f32; v * layout.f_card()];
    let mut loc_mat = vec![0.0f32; v * layout.f_loc()];
    for (i, s) in vocab.strings.iter().enumerate() {
        if s == VOCAB_EMPTY_STR || s == VOCAB_UNKNOWN_STR || s == VOCAB_UNREVEALED_STR {
            continue;
        }
        if let Ok(id) = db.id(s) {
            let feat = layout.encode_card(db.card(id));
            card_mat[i * layout.f_card()..(i + 1) * layout.f_card()].copy_from_slice(&feat);
        } else if let Ok(id) = db.loc_id(s) {
            let feat = layout.encode_loc(db.location(id));
            loc_mat[i * layout.f_loc()..(i + 1) * layout.f_loc()].copy_from_slice(&feat);
        }
    }
    (layout, card_mat, loc_mat)
}

pub fn nonzero_features(names: &[String], feat: &[f32]) -> Vec<(String, f32)> {
    names
        .iter()
        .zip(feat.iter())
        .filter(|(_, v)| **v != 0.0)
        .map(|(n, v)| (n.clone(), *v))
        .collect()
}

/// Precomputed synergy bits for one card (encoder globals).
#[derive(Clone, Debug)]
pub struct CardSynergy {
    pub align: usize,
    pub kind_unit: bool,
    pub kind_spell: bool,
    pub board_trigs: [bool; N_BOARD_TRIG],
    pub hand_trigs: [bool; N_TRIG],
    pub enablers: [bool; N_ENABLER],
}

impl Default for CardSynergy {
    fn default() -> Self {
        CardSynergy {
            align: 2,
            kind_unit: false,
            kind_spell: false,
            board_trigs: [false; N_BOARD_TRIG],
            hand_trigs: [false; N_TRIG],
            enablers: [false; N_ENABLER],
        }
    }
}

impl CardSynergy {
    pub fn of(card: &CardDef) -> Self {
        let mut s = CardSynergy {
            align: align_index(card.alignment),
            kind_unit: card.kind == Kind::Unit,
            kind_spell: card.kind == Kind::Spell,
            ..CardSynergy::default()
        };
        s.align = align_index(card.alignment);
        s.kind_unit = card.kind == Kind::Unit;
        s.kind_spell = card.kind == Kind::Spell;
        {
            let mut trigs = Vec::new();
            let mut ops = Vec::new();
            walk_card(card, &mut |t| trigs.push(trigger_tag(t)), &mut |e| {
                match e {
                    Effect::Discard { .. } => ops.push(0),
                    Effect::Destroy { .. } => ops.push(1),
                    Effect::Move { .. } => ops.push(2),
                    _ => {}
                }
            });
            for tag in trigs {
                s.hand_trigs[trig_index(tag)] = true;
                if let Some(i) = BOARD_TRIG_TAGS.iter().position(|&x| x == tag) {
                    s.board_trigs[i] = true;
                }
                if tag == "trig_death_or_discarded" {
                    if let Some(i) = BOARD_TRIG_TAGS.iter().position(|&x| x == "trig_death") {
                        s.board_trigs[i] = true;
                    }
                }
            }
            for i in ops {
                s.enablers[i] = true;
            }
        }
        if card.spell.is_some() {
            s.hand_trigs[trig_index("trig_spell")] = true;
        }
        if card.game_start.is_some() {
            s.hand_trigs[trig_index("trig_game_start")] = true;
        }
        s
    }
}

fn align_index(a: Alignment) -> usize {
    match a {
        Alignment::Good => 0,
        Alignment::Evil => 1,
        Alignment::Neutral => 2,
    }
}

fn trig_index(tag: &str) -> usize {
    TRIG_TAGS.iter().position(|&t| t == tag).unwrap_or(0)
}

fn trigger_tag(t: &Trigger) -> &'static str {
    match t {
        Trigger::Reveal => "trig_reveal",
        Trigger::Death => "trig_death",
        Trigger::Attack => "trig_attack",
        Trigger::AfterCombat => "trig_after_combat",
        Trigger::RoundStart => "trig_round_start",
        Trigger::SurvivedDamage { .. } => "trig_survived_damage",
        Trigger::DamagesBarrier => "trig_damages_barrier",
        Trigger::EntersHand { .. } => "trig_enters_hand",
        Trigger::EntersPlay { .. } | Trigger::Summoned { .. } => "trig_enters_play",
        Trigger::Played { .. } => "trig_played",
        Trigger::SpellPlayed { .. } => "trig_spell_played",
        Trigger::Discard { .. } => "trig_discard",
        Trigger::Discarded => "trig_discarded",
        Trigger::FirstDiscardEachRound { .. } => "trig_first_discard_each_round",
        Trigger::DeathOrDiscarded => "trig_death_or_discarded",
        Trigger::Damaged => "trig_damaged",
        Trigger::Healed { .. } => "trig_healed",
        Trigger::Kill => "trig_kill",
        Trigger::Moved { .. } => "trig_moved",
        Trigger::ReturnedToHand { .. } => "trig_enters_hand",
        Trigger::BeforeCombat => "trig_before_combat",
        Trigger::BarrierDamaged { .. } => "trig_barrier_damaged",
        Trigger::AtRound { .. } => "trig_at_round",
        Trigger::Filled { .. } => "trig_filled",
        Trigger::EnterFromGraveyard => "trig_enter_from_graveyard",
        Trigger::WouldBeDrawn => "trig_would_be_drawn",
        Trigger::Unknown => "trig_unknown",
    }
}

fn walk_card(card: &CardDef, on_trig: &mut impl FnMut(&Trigger), on_eff: &mut impl FnMut(&Effect)) {
    for a in &card.abilities {
        walk_ability(a, on_trig, on_eff);
    }
    for body in card.spell.iter().chain(card.game_start.iter()) {
        for e in &body.effects {
            walk_effect(e, on_trig, on_eff);
        }
    }
}

fn walk_ability(a: &Ability, on_trig: &mut impl FnMut(&Trigger), on_eff: &mut impl FnMut(&Effect)) {
    match a {
        Ability::Triggered { on, effects, .. } => {
            on_trig(on);
            for e in effects {
                walk_effect(e, on_trig, on_eff);
            }
        }
        Ability::Static { .. } => {}
    }
}

fn walk_effect(e: &Effect, on_trig: &mut impl FnMut(&Trigger), on_eff: &mut impl FnMut(&Effect)) {
    on_eff(e);
    match e {
        Effect::Choose { options } => {
            for b in options {
                for x in b {
                    walk_effect(x, on_trig, on_eff);
                }
            }
        }
        Effect::If { then, otherwise, .. } => {
            for x in then {
                walk_effect(x, on_trig, on_eff);
            }
            if let Some(o) = otherwise {
                for x in o {
                    walk_effect(x, on_trig, on_eff);
                }
            }
        }
        Effect::Delayed { effects, .. } | Effect::Chance { effects, .. } => {
            for x in effects {
                walk_effect(x, on_trig, on_eff);
            }
        }
        Effect::Emblem { ability, .. } => walk_ability(ability, on_trig, on_eff),
        Effect::Destroy { then, .. } => {
            if let Some(t) = then {
                for x in t {
                    walk_effect(x, on_trig, on_eff);
                }
            }
        }
        _ => {}
    }
}

struct Acc<'a> {
    index: &'a HashMap<String, usize>,
    val: Vec<f32>,
}

impl<'a> Acc<'a> {
    fn new(names: &[String], index: &'a HashMap<String, usize>) -> Self {
        Acc {
            index,
            val: vec![0.0; names.len()],
        }
    }

    fn set(&mut self, name: &str, v: f32) {
        if let Some(&i) = self.index.get(name) {
            self.val[i] = v;
        }
    }

    fn add(&mut self, name: &str, v: f32) {
        if let Some(&i) = self.index.get(name) {
            self.val[i] += v;
        }
    }

    fn one(&mut self, name: &str) {
        self.set(name, 1.0);
    }
}

fn fill_card_identity(acc: &mut Acc, card: &CardDef) {
    match card.kind {
        Kind::Unit => acc.one("kind_unit"),
        Kind::Spell => acc.one("kind_spell"),
    }
    if card.legendary {
        acc.one("legendary");
    }
    if card.token {
        acc.one("token");
    }
    if card.uncastable {
        acc.one("uncastable");
    }
    acc.set("cost", card.cost as f32 / 10.0);
    acc.set("power", card.power as f32 / 10.0);
    acc.set("health", card.health as f32 / 10.0);
    match card.alignment {
        Alignment::Good => acc.one("align_good"),
        Alignment::Evil => acc.one("align_evil"),
        Alignment::Neutral => acc.one("align_neutral"),
    }
    fill_traits(acc, "trait", &card.traits);
}

fn fill_traits(acc: &mut Acc, prefix: &str, t: &Traits) {
    if t.first_strike {
        acc.one(&format!("{prefix}_first_strike"));
    }
    if t.double_attack {
        acc.one(&format!("{prefix}_double_attack"));
    }
    if t.trample {
        acc.one(&format!("{prefix}_trample"));
    }
    if t.deathtouch {
        acc.one(&format!("{prefix}_deathtouch"));
    }
    if t.defender {
        acc.one(&format!("{prefix}_defender"));
    }
    if t.shield {
        acc.one(&format!("{prefix}_shield"));
    }
    if t.rebirth {
        acc.one(&format!("{prefix}_rebirth"));
    }
    if t.movable {
        acc.one(&format!("{prefix}_movable"));
    }
    if t.stun {
        acc.one(&format!("{prefix}_stun"));
    }
    if t.temporary {
        acc.one(&format!("{prefix}_temporary"));
    }
    if let Some(n) = t.snipe {
        acc.set(&format!("{prefix}_snipe"), n as f32 / 5.0);
    }
}

fn fill_abilities(acc: &mut Acc, abs: &[Ability]) {
    for a in abs {
        match a {
            Ability::Triggered {
                on,
                effects,
                cond,
                first_only,
                once_per_round,
                ..
            } => {
                acc.one(trigger_tag(on));
                if *first_only {
                    acc.one("abil_first_only");
                }
                if *once_per_round {
                    acc.one("abil_once_per_round");
                }
                if let Some(c) = cond {
                    acc.one("abil_cond");
                    fill_cond(acc, c);
                }
                for e in effects {
                    fill_effect(acc, e);
                }
            }
            Ability::Static { modifier, .. } => fill_mod(acc, modifier),
        }
    }
}

fn fill_body(acc: &mut Acc, body: &Body) {
    for e in &body.effects {
        fill_effect(acc, e);
    }
}

fn fill_cond(acc: &mut Acc, c: &Condition) {
    match c {
        Condition::OnMiddleSpace => acc.one("cond_on_middle_space"),
        Condition::TargetSurvived => acc.one("cond_target_survived"),
        Condition::Exists { what } => {
            acc.one("cond_exists");
            fill_sel(acc, what);
        }
        Condition::WinningHere | Condition::LosingHere => acc.one("cond_winning_here"),
        Condition::AnyMovedThisRound => acc.one("cond_exists"),
        // Little John (`EnemyPlayedHereThisRound`), Sherlock (`EnemyPlayedHerePresent`),
        // and Watson (ThisRound, negated) all map to the same slot. After the
        // 0.9.1 snapshot they still emit `cond_enemy_played_here` in this order;
        // vocab and layout are unchanged. Runtime now reads `State.planned_here`
        // instead of revealed-only `played_this_round` / still-present units.
        Condition::EnemyPlayedHereThisRound
        | Condition::EnemyPlayedHerePresent
        | Condition::DidNotPlayHereThisRound { .. } => {
            acc.one("cond_enemy_played_here")
        }
        Condition::BoundMatches { filter, .. } => {
            acc.one("cond_bound_matches");
            fill_filter(acc, filter);
        }
        Condition::NotInHand { .. } => acc.one("cond_not_in_hand"),
        Condition::InHand => acc.one("cond_in_hand"),
        Condition::Unknown => acc.one("cond_unknown"),
    }
}

fn fill_effect(acc: &mut Acc, e: &Effect) {
    match e {
        Effect::Damage {
            target,
            amount,
            source,
            ..
        } => {
            acc.one("op_damage");
            fill_sel(acc, target);
            if let Some(s) = source {
                fill_sel(acc, s);
            }
            fill_amount(acc, amount, "op_damage_amt", 10.0);
        }
        Effect::Destroy { target, then, .. } => {
            acc.one("op_destroy");
            fill_sel(acc, target);
            if let Some(t) = then {
                for x in t {
                    fill_effect(acc, x);
                }
            }
        }
        Effect::Heal { target, amount } => {
            acc.one("op_heal");
            fill_sel(acc, target);
            match amount {
                HealAmount::All(_) => acc.one("op_heal_all"),
                HealAmount::Amount(a) => fill_amount(acc, a, "op_heal_amt", 10.0),
            }
        }
        Effect::Buff {
            target,
            power,
            health,
            power_amount,
            health_amount,
            multiply_power,
            ..
        } => {
            acc.one("op_buff");
            fill_sel(acc, target);
            if let Some(p) = power {
                acc.add("op_buff_power", *p as f32 / 10.0);
            }
            if let Some(h) = health {
                acc.add("op_buff_health", *h as f32 / 10.0);
            }
            if let Some(a) = power_amount {
                fill_amount(acc, a, "op_buff_power", 10.0);
            }
            if let Some(a) = health_amount {
                fill_amount(acc, a, "op_buff_health", 10.0);
            }
            if let Some(m) = multiply_power {
                acc.add("op_buff_multiply_power", *m as f32 / 4.0);
            }
        }
        Effect::Grant { target, traits, .. } => {
            acc.one("op_grant");
            fill_sel(acc, target);
            fill_traits(acc, "grant", traits);
            if traits.stun {
                acc.one("op_stun");
            }
        }
        Effect::Summon {
            copy_of,
            from_graveyard,
            place,
            count,
            traits,
            ..
        } => {
            acc.one("op_summon");
            if let Some(s) = copy_of {
                fill_sel(acc, s);
            }
            if let Some(s) = from_graveyard {
                fill_sel(acc, s);
            }
            fill_side_opt(acc, place.side);
            acc.add("op_summon_count", count.unwrap_or(1) as f32 / 3.0);
            if let Some(t) = traits {
                fill_traits(acc, "grant", t);
            }
        }
        Effect::AddToHand {
            random,
            count,
            from_graveyard,
            traits,
            ..
        } => {
            acc.one("op_add_to_hand");
            if let Some(f) = random {
                fill_filter(acc, f);
            }
            if let Some(s) = from_graveyard {
                fill_sel(acc, s);
            }
            if let Some(n) = count {
                acc.add("op_draw_count", *n as f32 / 5.0);
            }
            if let Some(t) = traits {
                fill_traits(acc, "grant", t);
            }
        }
        Effect::Draw {
            count,
            player,
            filter,
            ..
        } => {
            acc.one("op_draw");
            acc.add("op_draw_count", count.unwrap_or(1) as f32 / 5.0);
            fill_player(acc, player.as_deref());
            if let Some(f) = filter {
                fill_filter(acc, f);
            }
        }
        Effect::Discard {
            target, player, ..
        } => {
            acc.one("op_discard");
            fill_sel(acc, target);
            fill_player(acc, player.as_deref());
        }
        Effect::Move { target, .. } => {
            acc.one("op_move");
            fill_sel(acc, target);
        }
        Effect::ReturnToHand { target, .. } => {
            acc.one("op_return");
            fill_sel(acc, target);
        }
        Effect::Mana {
            amount, player, ..
        } => {
            acc.one("op_mana");
            acc.add("op_mana_amt", *amount as f32 / 5.0);
            fill_player(acc, player.as_deref());
        }
        Effect::Choose { options } => {
            acc.one("op_choose");
            for b in options {
                for x in b {
                    fill_effect(acc, x);
                }
            }
        }
        Effect::If {
            cond,
            then,
            otherwise,
        } => {
            acc.one("op_if");
            acc.one("abil_cond");
            fill_cond(acc, cond);
            for x in then {
                fill_effect(acc, x);
            }
            if let Some(o) = otherwise {
                for x in o {
                    fill_effect(acc, x);
                }
            }
        }
        Effect::Delayed { effects, .. } => {
            acc.one("op_delayed");
            for x in effects {
                fill_effect(acc, x);
            }
        }
        Effect::Emblem { ability, .. } => {
            acc.one("op_emblem");
            fill_abilities(acc, std::slice::from_ref(ability));
        }
        Effect::Transform {
            target, copy_of, ..
        } => {
            acc.one("op_transform");
            fill_sel(acc, target);
            if let Some(s) = copy_of {
                fill_sel(acc, s);
            }
        }
        Effect::Chance { effects, .. } => {
            acc.one("op_chance");
            for x in effects {
                fill_effect(acc, x);
            }
        }
        Effect::DestroyDeck { player } => {
            acc.one("op_destroy_deck");
            fill_player(acc, Some(player));
        }
        Effect::RuinLocation { target } => {
            acc.one("op_ruin_location");
            fill_sel(acc, target);
        }
        Effect::RemoveAbilities { target } => {
            acc.one("op_remove_abilities");
            fill_sel(acc, target);
        }
        Effect::Repeat { .. } => acc.one("op_repeat"),
        Effect::ShuffleIntoDeck { count, player, .. } => {
            acc.one("op_shuffle");
            acc.add("op_summon_count", *count as f32 / 3.0);
            fill_player(acc, Some(player));
        }
        Effect::Cast { .. } => acc.one("op_cast"),
        Effect::Unknown => acc.one("op_unknown"),
    }
}

fn fill_mod(acc: &mut Acc, m: &Modifier) {
    match m {
        Modifier::RedirectBarrierDamage => acc.one("mod_redirect"),
        Modifier::KeepMana => acc.one("mod_keep_mana"),
        Modifier::BarrierRespawn { health } => {
            acc.one("mod_barrier_respawn");
            acc.set("mod_barrier_respawn_hp", *health as f32 / 40.0);
        }
        Modifier::DamageMultiplier { factor, .. } => {
            acc.one("mod_damage_mult");
            acc.set("mod_damage_mult_factor", *factor as f32 / 4.0);
        }
        Modifier::Cost { delta, set_to, cards, .. } => {
            acc.one("mod_cost");
            if let Some(d) = delta {
                acc.add("mod_cost_delta", *d as f32 / 5.0);
            }
            if let Some(s) = set_to {
                acc.set("mod_cost_set", *s as f32 / 10.0);
            }
            if let Some(f) = cards {
                fill_filter(acc, f);
            }
        }
        Modifier::Traits { target, traits } => {
            acc.one("mod_traits");
            fill_sel(acc, target);
            fill_traits(acc, "grant", traits);
        }
        Modifier::Stats { target, power, health, power_amount, health_amount, .. } => {
            acc.one("mod_stats");
            fill_sel(acc, target);
            if let Some(p) = power {
                acc.add("op_buff_power", *p as f32 / 10.0);
            }
            if let Some(h) = health {
                acc.add("op_buff_health", *h as f32 / 10.0);
            }
            if let Some(a) = power_amount {
                fill_amount(acc, a, "op_buff_power", 10.0);
            }
            if let Some(a) = health_amount {
                fill_amount(acc, a, "op_buff_health", 10.0);
            }
        }
        Modifier::Suppress { .. } => acc.one("mod_suppress"),
        Modifier::RepeatAbilities { .. } => acc.one("mod_repeat_abilities"),
        Modifier::HealBecomesDamage { .. } => acc.one("mod_heal_becomes_damage"),
        Modifier::RemoveAbilities { .. } => acc.one("mod_remove_abilities"),
        Modifier::AcrossHasTraits { traits } => {
            acc.one("mod_across_has_traits");
            fill_traits(acc, "grant", traits);
        }
        Modifier::RepeatFirstSpellEachRound => acc.one("mod_repeat_first_spell"),
        Modifier::PreventDamage { .. } => acc.one("mod_unknown"),
        Modifier::Unknown => acc.one("mod_unknown"),
    }
}

fn fill_sel(acc: &mut Acc, s: &Selector) {
    match s.pick {
        Pick::This => acc.one("tgt_self"),
        Pick::All => acc.one("tgt_all"),
        Pick::Random => acc.one("tgt_random"),
        Pick::Chosen => acc.one("tgt_chosen"),
        Pick::Leftmost | Pick::Rightmost => acc.one("tgt_adjacent"),
        _ => {}
    }
    fill_side_opt(acc, s.side);
    match s.scope {
        Some(Scope::Here) => acc.one("tgt_here"),
        Some(Scope::OtherLocations) => {
            acc.one("tgt_other_locations");
            acc.one("tgt_adjacent");
        }
        Some(Scope::Everywhere) => acc.one("tgt_everywhere"),
        None => {}
    }
    if let Some(f) = &s.filter {
        fill_filter(acc, f);
    }
}

fn fill_side_opt(acc: &mut Acc, side: Option<Side>) {
    match side {
        Some(Side::Ally) => acc.one("tgt_ally"),
        Some(Side::Enemy) => acc.one("tgt_enemy"),
        Some(Side::Any) => acc.one("tgt_any"),
        None => {}
    }
}

fn fill_player(acc: &mut Acc, player: Option<&str>) {
    match player {
        Some("self") => acc.one("tgt_owner"),
        Some("opponent") => acc.one("tgt_enemy"),
        Some("both") => acc.one("tgt_any"),
        _ => {}
    }
}

fn fill_filter(acc: &mut Acc, f: &Filter) {
    match f.alignment {
        Some(Alignment::Good) => acc.one("filter_align_good"),
        Some(Alignment::Evil) => acc.one("filter_align_evil"),
        Some(Alignment::Neutral) => acc.one("filter_align_neutral"),
        None => {}
    }
}

fn fill_amount(acc: &mut Acc, a: &Amount, amt_name: &str, scale: f32) {
    match a {
        Amount::Fixed(n) => acc.add(amt_name, *n as f32 / scale),
        Amount::Stat { of, .. } => {
            acc.one("amt_stat");
            fill_sel(acc, of);
        }
        Amount::Count { count, times } => {
            acc.one("amt_count");
            fill_sel(acc, count);
            if let Some(t) = times {
                acc.add(amt_name, *t as f32 / scale);
            }
        }
        Amount::Counter { .. } => acc.one("amt_counter"),
        Amount::Event { .. } => acc.one("amt_event"),
    }
}

fn fill_text(acc: &mut Acc, text: &str, words: &[String]) {
    let have: HashSet<String> = tokenize(text).into_iter().collect();
    for w in words {
        if have.contains(w) {
            acc.one(&format!("text_{w}"));
        }
    }
}

fn card_text(card: &CardDef) -> String {
    let mut s = card.text.clone();
    for a in &card.abilities {
        s.push('\n');
        s.push_str(match a {
            Ability::Triggered { printed, .. } | Ability::Static { printed, .. } => printed,
        });
    }
    for b in card.spell.iter().chain(card.game_start.iter()) {
        s.push('\n');
        s.push_str(&b.printed);
    }
    s
}

fn loc_text(loc: &LocationDef) -> String {
    let mut s = loc.text.clone();
    for a in &loc.abilities {
        s.push('\n');
        s.push_str(match a {
            Ability::Triggered { printed, .. } | Ability::Static { printed, .. } => printed,
        });
    }
    s
}

pub fn tokenize(s: &str) -> Vec<String> {
    let mut out = Vec::new();
    let mut cur = String::new();
    for c in s.chars() {
        if c.is_ascii_alphanumeric() {
            cur.push(c.to_ascii_lowercase());
        } else if !cur.is_empty() {
            out.push(std::mem::take(&mut cur));
        }
    }
    if !cur.is_empty() {
        out.push(cur);
    }
    out
}

fn text_vocab(db: &CardDb) -> Vec<String> {
    let mut counts: BTreeMap<String, usize> = BTreeMap::new();
    for c in &db.cards {
        let mut seen = HashSet::new();
        for w in tokenize(&card_text(c)) {
            if seen.insert(w.clone()) {
                *counts.entry(w).or_insert(0) += 1;
            }
        }
    }
    for l in &db.locations {
        let mut seen = HashSet::new();
        for w in tokenize(&loc_text(l)) {
            if seen.insert(w.clone()) {
                *counts.entry(w).or_insert(0) += 1;
            }
        }
    }
    counts
        .into_iter()
        .filter(|(_, n)| *n >= 2)
        .map(|(w, _)| w)
        .collect()
}

fn index_of(names: &[String]) -> HashMap<String, usize> {
    names
        .iter()
        .enumerate()
        .map(|(i, n)| (n.clone(), i))
        .collect()
}

/// Map a current feature vector onto a trained `W_f` by name.
/// Missing trained features contribute 0; extra current features are ignored.
pub fn map_features_by_name(
    current_names: &[String],
    current: &[f32],
    trained_names: &[String],
) -> Vec<f32> {
    let idx: HashMap<&str, usize> = current_names
        .iter()
        .enumerate()
        .map(|(i, n)| (n.as_str(), i))
        .collect();
    let mut out = vec![0.0f32; trained_names.len()];
    for (t, name) in trained_names.iter().enumerate() {
        if let Some(&c) = idx.get(name.as_str()) {
            if c < current.len() {
                out[t] = current[c];
            }
        }
    }
    out
}
