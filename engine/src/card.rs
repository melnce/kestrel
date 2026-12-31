//! Card and location data, deserialised from the closed schema
//! (`schema/cards.schema.json`). The schema is the gate for shape; this module
//! only mirrors it. Constructs the engine does not implement yet parse as
//! `Unknown` and make a card unsupported (see `CardDef::unsupported`).

use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, Copy, PartialEq, Eq, Deserialize, Serialize)]
#[serde(rename_all = "camelCase")]
pub enum Kind {
    Unit,
    Spell,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Deserialize, Serialize)]
#[serde(rename_all = "camelCase")]
pub enum Alignment {
    Good,
    Evil,
    Neutral,
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Deserialize, Serialize)]
#[serde(rename_all = "camelCase")]
pub enum Rarity {
    #[default]
    Unknown,
    Common,
    Rare,
    VeryRare,
    UltraRare,
}

fn default_true() -> bool {
    true
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Deserialize, Serialize)]
#[serde(rename_all = "camelCase", default)]
pub struct Traits {
    pub first_strike: bool,
    pub double_attack: bool,
    pub trample: bool,
    pub deathtouch: bool,
    pub defender: bool,
    pub shield: bool,
    pub rebirth: bool,
    pub movable: bool,
    pub stun: bool,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub snipe: Option<u32>,
    pub temporary: bool,
}

impl Traits {
    /// No keyword traits printed on the card (Move, First Strike, Snipe, etc.).
    pub fn is_empty(&self) -> bool {
        *self == Self::default()
    }

    /// Add every trait set in `g` (a grant never removes).
    pub fn merge(&mut self, g: &Traits) {
        self.first_strike |= g.first_strike;
        self.double_attack |= g.double_attack;
        self.trample |= g.trample;
        self.deathtouch |= g.deathtouch;
        self.defender |= g.defender;
        self.shield |= g.shield;
        self.rebirth |= g.rebirth;
        self.movable |= g.movable;
        self.stun |= g.stun;
        self.temporary |= g.temporary;
        if let Some(n) = g.snipe {
            self.snipe = Some(self.snipe.map_or(n, |m| m.max(n)));
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Deserialize)]
#[serde(rename_all = "camelCase")]
pub enum Side {
    Ally,
    Enemy,
    Any,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Deserialize)]
#[serde(rename_all = "camelCase")]
pub enum Of {
    Character,
    Barrier,
    CharacterOrBarrier,
    Space,
    Card,
    Location,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Deserialize)]
#[serde(rename_all = "camelCase")]
pub enum Scope {
    Here,
    OtherLocations,
    Everywhere,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Deserialize)]
#[serde(rename_all = "camelCase")]
pub enum Zone {
    Field,
    Hand,
    Deck,
    Graveyard,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Deserialize)]
#[serde(rename_all = "camelCase")]
pub enum Pick {
    #[serde(rename = "self")]
    This,
    Across,
    Chosen,
    Random,
    All,
    Lowest,
    Highest,
    Bound,
    EventSubject,
    Leftmost,
    Rightmost,
    Top,
    AllExceptHighest,
}

#[derive(Debug, Clone, Default, Deserialize)]
#[serde(rename_all = "camelCase", default)]
pub struct Filter {
    pub alignment: Option<Alignment>,
    pub kind: Option<String>,
    pub cost_min: Option<u32>,
    pub cost_max: Option<u32>,
    pub cost_parity: Option<String>,
    pub power_min: Option<u32>,
    pub damaged: Option<bool>,
    pub undamaged: Option<bool>,
    pub no_abilities: Option<bool>,
    pub other: Option<bool>,
    pub name: Option<String>,
    pub moved_this_round: Option<bool>,
    pub played_this_round: Option<bool>,
    pub changed_location: Option<bool>,
    pub legendary: Option<bool>,
    pub has_trait: Option<String>,
    /// Board: the unit does not currently have this effective trait (Esmeralda).
    pub lacks_trait: Option<String>,
}

#[derive(Debug, Clone, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct Selector {
    pub pick: Pick,
    pub side: Option<Side>,
    pub of: Option<Of>,
    pub zone: Option<Zone>,
    pub zones: Option<Vec<Zone>>,
    pub scope: Option<Scope>,
    pub at_ref: Option<String>,
    pub filter: Option<Filter>,
    pub count: Option<u32>,
    pub by: Option<String>,
    #[serde(rename = "ref")]
    pub reference: Option<String>,
    /// Bind this selection (`damage.source.as`, etc.).
    #[serde(rename = "as")]
    pub bind: Option<String>,
}

#[derive(Debug, Clone, Deserialize)]
#[serde(untagged)]
pub enum Amount {
    Fixed(i32),
    Stat { stat: String, of: Box<Selector> },
    Count { count: Box<Selector>, times: Option<i32> },
    Counter { counter: String, times: Option<i32> },
    Event { event: String },
}

#[derive(Debug, Clone, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct Where {
    pub space: String,
    pub location: Option<String>,
    pub side: Option<Side>,
}

#[derive(Debug, Clone, Deserialize)]
#[serde(untagged)]
pub enum HealAmount {
    All(AllMarker),
    Amount(Amount),
}

#[derive(Debug, Clone, Deserialize)]
pub enum AllMarker {
    #[serde(rename = "all")]
    All,
}

#[derive(Debug, Clone, Deserialize)]
#[serde(tag = "op", rename_all = "camelCase")]
pub enum Effect {
    Damage {
        target: Selector,
        amount: Amount,
        source: Option<Selector>,
        #[serde(rename = "as")]
        bind: Option<String>,
    },
    Destroy {
        target: Selector,
        #[serde(rename = "as")]
        bind: Option<String>,
        /// Run only if a character was actually destroyed (Trash for Treasure).
        #[serde(default)]
        then: Option<Vec<Effect>>,
    },
    Heal {
        target: Selector,
        amount: HealAmount,
    },
    Buff {
        target: Selector,
        power: Option<i32>,
        health: Option<i32>,
        #[serde(rename = "powerAmount")]
        power_amount: Option<Amount>,
        #[serde(rename = "healthAmount")]
        health_amount: Option<Amount>,
        #[serde(rename = "multiplyPower")]
        multiply_power: Option<i32>,
        until: Option<String>,
    },
    Grant {
        target: Selector,
        #[serde(default)]
        traits: Traits,
        until: Option<String>,
        #[serde(default, rename = "randomOf")]
        random_of: Vec<String>,
        /// Pick only among `randomOf` keys the target does not already have
        /// (printed, granted, or from a static). Enchanted Forest only.
        #[serde(default, rename = "amongMissing")]
        among_missing: bool,
    },
    Summon {
        card: Option<String>,
        #[serde(rename = "copyOf")]
        copy_of: Option<Selector>,
        #[serde(rename = "fromGraveyard")]
        from_graveyard: Option<Selector>,
        #[serde(rename = "fromDeck")]
        from_deck: Option<Selector>,
        #[serde(rename = "where")]
        place: Where,
        count: Option<u32>,
        traits: Option<Traits>,
        #[serde(default)]
        base: bool,
        power: Option<i32>,
        health: Option<i32>,
        /// If true, the summoned copy runs its own On Reveal after it enters.
        /// Default false: graveyard/deck/token summons, Tweedledum-style copies,
        /// and Echo Cavern copies do not reveal. Cloning Lab and Reflecting Pool set this.
        #[serde(default)]
        reveal: bool,
    },
    AddToHand {
        card: Option<String>,
        random: Option<Filter>,
        count: Option<u32>,
        #[serde(rename = "costDelta")]
        cost_delta: Option<i32>,
        traits: Option<Traits>,
        #[serde(rename = "fromGraveyard")]
        from_graveyard: Option<Selector>,
        #[serde(rename = "as")]
        bind: Option<String>,
    },
    Draw {
        count: Option<u32>,
        player: Option<String>,
        from: Option<String>,
        filter: Option<Filter>,
        pick: Option<String>,
        #[serde(rename = "setCost")]
        set_cost: Option<u32>,
        #[serde(rename = "as")]
        bind: Option<String>,
    },
    Discard {
        target: Selector,
        player: Option<String>,
        #[serde(rename = "as")]
        bind: Option<String>,
    },
    Move {
        target: Selector,
        to: String,
        #[serde(rename = "as")]
        bind: Option<String>,
        /// Pull enemy face-down planned characters as well as revealed ones
        /// (Jabberwock). Default false: other moves never touch face-down cards. [A38]
        #[serde(default, rename = "includeFaceDown")]
        include_face_down: bool,
    },
    ReturnToHand {
        target: Selector,
        #[serde(rename = "as")]
        bind: Option<String>,
        #[serde(rename = "andAcross")]
        and_across: Option<bool>,
    },
    Mana {
        amount: i32,
        when: String,
        player: Option<String>,
    },
    Choose {
        options: Vec<Vec<Effect>>,
    },
    If {
        cond: Condition,
        then: Vec<Effect>,
        #[serde(rename = "else")]
        otherwise: Option<Vec<Effect>>,
    },
    Delayed {
        at: String,
        #[serde(rename = "do")]
        effects: Vec<Effect>,
    },
    Emblem {
        ability: Box<Ability>,
        until: String,
    },
    Transform {
        target: Selector,
        into: Option<String>,
        #[serde(rename = "copyOf")]
        copy_of: Option<Selector>,
    },
    Chance {
        percent: u32,
        #[serde(rename = "do")]
        effects: Vec<Effect>,
    },
    DestroyDeck {
        player: String,
    },
    RuinLocation {
        target: Selector,
    },
    RemoveAbilities {
        target: Selector,
    },
    Repeat {
        what: String,
    },
    ShuffleIntoDeck {
        card: String,
        count: u32,
        player: String,
    },
    Cast {
        card: String,
    },
    #[serde(other)]
    Unknown,
}

#[derive(Debug, Clone, Deserialize)]
#[serde(tag = "is", rename_all = "camelCase")]
pub enum Condition {
    OnMiddleSpace,
    TargetSurvived,
    Exists {
        what: Selector,
    },
    WinningHere,
    LosingHere,
    AnyMovedThisRound,
    EnemyPlayedHereThisRound,
    EnemyPlayedHerePresent,
    DidNotPlayHereThisRound {
        player: Option<String>,
    },
    BoundMatches {
        #[serde(rename = "ref")]
        reference: String,
        filter: Filter,
    },
    NotInHand {
        card: String,
    },
    InHand,
    #[serde(other)]
    Unknown,
}

#[derive(Debug, Clone, Deserialize)]
#[serde(tag = "event", rename_all = "camelCase")]
pub enum Trigger {
    Reveal,
    Death,
    Attack,
    AfterCombat,
    RoundStart,
    SurvivedDamage {
        side: Option<Side>,
        scope: Option<Scope>,
        filter: Option<Filter>,
        player: Option<String>,
    },
    DamagesBarrier,
    EntersHand {
        player: Option<String>,
    },
    EntersPlay {
        side: Option<Side>,
        scope: Option<Scope>,
        filter: Option<Filter>,
    },
    Summoned {
        side: Option<Side>,
        scope: Option<Scope>,
        filter: Option<Filter>,
    },
    Played {
        side: Option<Side>,
        scope: Option<Scope>,
        filter: Option<Filter>,
        player: Option<String>,
    },
    SpellPlayed {
        side: Option<Side>,
        scope: Option<Scope>,
        filter: Option<Filter>,
        player: Option<String>,
    },
    Discard {
        side: Option<Side>,
        scope: Option<Scope>,
        filter: Option<Filter>,
        player: Option<String>,
    },
    Discarded,
    FirstDiscardEachRound {
        side: Option<Side>,
        scope: Option<Scope>,
        filter: Option<Filter>,
        player: Option<String>,
    },
    DeathOrDiscarded,
    Damaged,
    Healed {
        side: Option<Side>,
        scope: Option<Scope>,
        filter: Option<Filter>,
        player: Option<String>,
    },
    Kill,
    Moved {
        side: Option<Side>,
        scope: Option<Scope>,
        filter: Option<Filter>,
        player: Option<String>,
    },
    ReturnedToHand {
        side: Option<Side>,
        scope: Option<Scope>,
        filter: Option<Filter>,
        player: Option<String>,
    },
    BeforeCombat,
    BarrierDamaged {
        side: Option<Side>,
        scope: Option<Scope>,
        filter: Option<Filter>,
        player: Option<String>,
    },
    AtRound {
        round: u32,
    },
    Filled {
        side: Option<Side>,
        scope: Option<Scope>,
        filter: Option<Filter>,
        player: Option<String>,
    },
    EnterFromGraveyard,
    WouldBeDrawn,
    #[serde(other)]
    Unknown,
}

#[derive(Debug, Clone, Deserialize)]
#[serde(tag = "mod", rename_all = "camelCase")]
pub enum Modifier {
    RedirectBarrierDamage,
    KeepMana,
    BarrierRespawn { health: i32 },
    DamageMultiplier { factor: i32, from: Option<Side>, scope: Option<Scope> },
    Cost {
        cards: Option<Filter>,
        delta: Option<i32>,
        #[serde(rename = "setTo")]
        set_to: Option<u32>,
        player: Option<String>,
        round: Option<u32>,
        #[serde(rename = "thisRound")]
        this_round: Option<bool>,
    },
    Traits { target: Selector, traits: Traits },
    Stats {
        target: Selector,
        power: Option<i32>,
        health: Option<i32>,
        #[serde(rename = "powerAmount")]
        power_amount: Option<Amount>,
        #[serde(rename = "healthAmount")]
        health_amount: Option<Amount>,
        #[serde(rename = "powerEqualsHealth")]
        power_equals_health: Option<bool>,
    },
    Suppress {
        abilities: Vec<String>,
        scope: Option<Scope>,
    },
    RepeatAbilities {
        abilities: String,
        scope: Option<Scope>,
    },
    HealBecomesDamage { side: Side },
    RemoveAbilities { scope: Option<Scope> },
    AcrossHasTraits { traits: Traits },
    RepeatFirstSpellEachRound,
    PreventDamage {
        from: Option<Side>,
        filter: Option<Filter>,
    },
    #[serde(other)]
    Unknown,
}

#[derive(Debug, Clone, Deserialize)]
#[serde(untagged)]
pub enum Ability {
    Triggered {
        on: Trigger,
        #[serde(rename = "do")]
        effects: Vec<Effect>,
        #[serde(rename = "if")]
        cond: Option<Condition>,
        zone: Option<Zone>,
        #[serde(default, rename = "firstOnly")]
        first_only: bool,
        #[serde(default, rename = "oncePerRound")]
        once_per_round: bool,
        printed: String,
    },
    Static {
        #[serde(rename = "static")]
        modifier: Modifier,
        printed: String,
    },
}

#[derive(Debug, Clone, Deserialize)]
pub struct Body {
    #[serde(rename = "do")]
    pub effects: Vec<Effect>,
    pub printed: String,
}

#[derive(Debug, Clone, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct CardDef {
    pub id: String,
    pub name: String,
    /// Printed rules text from the card JSON (`text`). Empty in hand-built test cards.
    #[serde(default)]
    pub text: String,
    pub kind: Kind,
    #[serde(default)]
    pub token: bool,
    #[serde(default)]
    pub legendary: bool,
    pub cost: i32,
    #[serde(default)]
    pub power: i32,
    #[serde(default)]
    pub health: i32,
    pub alignment: Alignment,
    #[serde(default)]
    pub traits: Traits,
    #[serde(default)]
    pub abilities: Vec<Ability>,
    pub spell: Option<Body>,
    pub game_start: Option<Body>,
    #[serde(default)]
    pub uncastable: bool,
    /// Keyword Move once per round instead of once per game (Dorothy).
    #[serde(default)]
    pub move_each_round: bool,
    /// First construct this engine does not execute, filled when loading.
    #[serde(skip)]
    pub unhandled: Option<String>,
    /// Printed static ability. Set in `CardDb::finish`.
    #[serde(skip)]
    pub has_statics: bool,
    /// Static that populates `BoardView` (not KeepMana / damageMultiplier / etc.).
    #[serde(skip)]
    pub has_view_statics: bool,
    /// `mod:removeAbilities` static.
    #[serde(skip)]
    pub has_silence: bool,
    /// `mod:damageMultiplier` static.
    #[serde(skip)]
    pub has_damage_mult: bool,
    /// `mod:redirectBarrierDamage` static.
    #[serde(skip)]
    pub has_redirect: bool,
    /// Printed triggered ability. Set in `CardDb::finish`.
    #[serde(skip)]
    pub has_triggered: bool,
}

#[derive(Debug, Clone, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct LocationDef {
    pub id: String,
    pub name: String,
    /// Printed rules text from the location JSON (`text`). Empty in hand-built test locations.
    #[serde(default)]
    pub text: String,
    #[serde(default)]
    pub rarity: Rarity,
    /// When false, the location is omitted from the default random pool.
    /// Missing in JSON means in the pool. Switched-off locations still work
    /// when chosen explicitly.
    #[serde(default = "default_true")]
    pub in_ranked_pool: bool,
    pub abilities: Vec<Ability>,
    #[serde(skip)]
    pub unhandled: Option<String>,
    /// Printed static ability. Set in `CardDb::finish`.
    #[serde(skip)]
    pub has_statics: bool,
    /// Static that populates `BoardView` (not KeepMana / damageMultiplier / etc.).
    #[serde(skip)]
    pub has_view_statics: bool,
    /// `mod:removeAbilities` static.
    #[serde(skip)]
    pub has_silence: bool,
    /// `mod:damageMultiplier` static.
    #[serde(skip)]
    pub has_damage_mult: bool,
}

impl Ability {
    pub fn is_unknown(&self) -> bool {
        match self {
            Ability::Triggered { on, effects, .. } => {
                matches!(on, Trigger::Unknown) || effects.iter().any(Effect::has_unknown)
            }
            Ability::Static { modifier, .. } => matches!(modifier, Modifier::Unknown),
        }
    }
}

impl Effect {
    pub fn has_unknown(&self) -> bool {
        match self {
            Effect::Unknown => true,
            Effect::Summon { card, copy_of, from_graveyard, from_deck, .. } => {
                card.is_none() && copy_of.is_none() && from_graveyard.is_none() && from_deck.is_none()
            }
            Effect::AddToHand { card, random, from_graveyard, .. } => {
                card.is_none() && random.is_none() && from_graveyard.is_none()
            }
            Effect::Choose { options } => options.iter().flatten().any(Effect::has_unknown),
            Effect::If { cond, then, otherwise } => {
                matches!(cond, Condition::Unknown)
                    || then.iter().any(Effect::has_unknown)
                    || otherwise.iter().flatten().any(Effect::has_unknown)
            }
            Effect::Destroy { then, .. } => then.iter().flatten().any(Effect::has_unknown),
            Effect::Delayed { effects, .. } | Effect::Chance { effects, .. } => {
                effects.iter().any(Effect::has_unknown)
            }
            Effect::Emblem { ability, .. } => ability.is_unknown(),
            Effect::Transform { copy_of, .. } => copy_of.as_ref().is_some_and(|s| {
                // nested unknown is walked by support.rs; serde always succeeds
                let _ = s;
                false
            }),
            _ => false,
        }
    }
}

impl CardDef {
    /// The first construct this engine cannot run yet, if any.
    pub fn unsupported(&self) -> Option<String> {
        if let Some(r) = &self.unhandled {
            return Some(r.clone());
        }
        for a in &self.abilities {
            if a.is_unknown() {
                return Some(match a {
                    Ability::Triggered { printed, .. } | Ability::Static { printed, .. } => printed.clone(),
                });
            }
        }
        for b in self.spell.iter().chain(self.game_start.iter()) {
            if b.effects.iter().any(Effect::has_unknown) {
                return Some(b.printed.clone());
            }
        }
        None
    }
}

impl LocationDef {
    /// The first construct this engine cannot run yet, if any.
    pub fn unsupported(&self) -> Option<String> {
        if let Some(r) = &self.unhandled {
            return Some(r.clone());
        }
        for a in &self.abilities {
            if a.is_unknown() {
                return Some(match a {
                    Ability::Triggered { printed, .. } | Ability::Static { printed, .. } => printed.clone(),
                });
            }
        }
        None
    }
}
