#!/usr/bin/env python3
"""Generate schema/cards.schema.json: the closed card + location schema.

Closed means: every object has additionalProperties false, and every union is
oneOf over objects with a const discriminator. One effect, one construction.
Run: python3 tools/gen_schema.py  (writes ../schema/cards.schema.json)
"""
import json
from pathlib import Path


def obj(props, required=(), **extra):
    o = {"type": "object", "properties": props, "additionalProperties": False}
    if required:
        o["required"] = list(required)
    o.update(extra)
    return o


def tagged(tag, value, props=None, required=()):
    p = {tag: {"const": value}}
    p.update(props or {})
    return obj(p, [tag, *required])


def ref(name):
    return {"$ref": f"#/$defs/{name}"}


INT = {"type": "integer"}
NAT = {"type": "integer", "minimum": 0}
POS = {"type": "integer", "minimum": 1}
STR = {"type": "string", "minLength": 1}
BOOL = {"type": "boolean"}
SIDE = {"enum": ["ally", "enemy", "any"]}
PLAYER = {"enum": ["self", "opponent", "both"]}
SCOPE = {"enum": ["here", "otherLocations", "everywhere"]}

TRAITS = obj({
    "firstStrike": BOOL, "doubleAttack": BOOL, "trample": BOOL,
    "deathtouch": BOOL, "defender": BOOL, "shield": BOOL, "rebirth": BOOL,
    "movable": BOOL, "stun": BOOL, "snipe": POS, "temporary": BOOL,
})

FILTER = obj({
    "alignment": {"enum": ["good", "evil", "neutral"]},
    "kind": {"enum": ["unit", "spell", "character", "card"]},
    "costMin": NAT, "costMax": NAT, "costParity": {"enum": ["even", "odd"]},
    "powerMin": NAT, "damaged": BOOL, "undamaged": BOOL,
    "noAbilities": BOOL, "other": BOOL, "name": STR,
    "movedThisRound": BOOL, "playedThisRound": BOOL, "changedLocation": BOOL,
    "legendary": BOOL,
    "hasTrait": {"enum": list(TRAITS["properties"].keys())},
    "lacksTrait": {"enum": list(TRAITS["properties"].keys())},
})

# Who or what an effect acts on.
SELECTOR = obj({
    "pick": {"enum": [
        "self",            # this card
        "across",          # the character across from this card
        "chosen",          # the player chooses at plan time (target)
        "random",          # uniform among matches
        "all",             # every match
        "lowest", "highest",  # by `by`; Boogeyman lowest power then health
        "bound",           # a value bound earlier with `as`
        "eventSubject",    # the card/barrier the trigger's event is about
        "rightmost", "leftmost",  # hand order
        "top",             # deck "top" (unordered; rulebook A1)
        "allExceptHighest",  # The Hill
    ]},
    "side": SIDE,
    "of": {"enum": ["character", "barrier", "characterOrBarrier", "space", "card", "location"]},
    "zone": {"enum": ["field", "hand", "deck", "graveyard"]},
    "zones": {"type": "array", "minItems": 2, "uniqueItems": True, "items": {"enum": ["field", "hand", "deck", "graveyard"]}},
    "scope": SCOPE,
    "atRef": STR,          # scope is the location of a bound value (Searing Light "there")
    "filter": ref("Filter"),
    "count": POS,
    "by": {"enum": ["power", "health", "cost"]},
    "ref": STR,
    "as": STR,             # bind this selection (Blow the House Down: damage.source.as)
}, ["pick"])

AMOUNT = {"oneOf": [
    NAT,
    obj({"stat": {"enum": ["power", "health", "cost", "damage"]}, "of": ref("Selector")}, ["stat", "of"]),
    obj({"count": ref("Selector"), "times": POS}, ["count"]),
    obj({"counter": {"enum": ["alliesMovedThisGame", "timesDiscardedThisGame", "returnedToHandThisGame"]}, "times": POS}, ["counter"]),
    obj({"event": {"const": "amount"}}, ["event"]),  # e.g. "deal that much damage"
]}

WHERE = obj({
    "space": {"enum": ["this", "chosen", "random", "each", "fill", "previous"]},
    "location": {"enum": ["here", "other", "eachOther", "random", "anotherRandom", "each"]},
    "side": {"enum": ["ally", "enemy"]},
}, ["space"])

UNTIL = {"enum": ["permanent", "endOfRound"]}

E = lambda op, props=None, req=(): tagged("op", op, {**(props or {}), "printed": STR, "as": STR}, req)

EFFECTS = [
    E("damage", {"target": ref("Selector"), "amount": ref("Amount"), "source": ref("Selector")}, ["target", "amount"]),
    E("destroy", {"target": ref("Selector"),
                  "then": {"type": "array", "items": ref("Effect")}}, ["target"]),
    E("heal", {"target": ref("Selector"), "amount": {"oneOf": [ref("Amount"), {"const": "all"}]}}, ["target", "amount"]),
    E("buff", {"target": ref("Selector"), "power": INT, "health": INT,
               "powerAmount": ref("Amount"), "healthAmount": ref("Amount"),
               "multiplyPower": POS, "until": UNTIL}, ["target"]),
    E("grant", {"target": ref("Selector"), "traits": ref("Traits"), "until": UNTIL,
               "randomOf": {"type": "array", "minItems": 1, "items": {"enum": list(TRAITS["properties"].keys())}},
               "amongMissing": BOOL},
      ["target", "traits"]),
    E("removeAbilities", {"target": ref("Selector")}, ["target"]),
    E("summon", {"card": STR, "copyOf": ref("Selector"), "fromGraveyard": ref("Selector"),
                 "fromDeck": ref("Selector"),
                 "where": ref("Where"), "count": POS, "power": INT, "health": INT,
                 "traits": ref("Traits"), "base": BOOL, "reveal": BOOL}, ["where"]),
    E("addToHand", {"card": STR, "random": ref("Filter"), "count": POS, "costDelta": INT,
                    "traits": ref("Traits"), "fromGraveyard": ref("Selector")}),
    E("draw", {"player": PLAYER, "count": POS, "from": {"enum": ["ownDeck", "opponentDeck"]},
               "filter": ref("Filter"), "pick": {"enum": ["random", "highestCost"]}, "setCost": NAT}),
    E("discard", {"target": ref("Selector"), "player": PLAYER}, ["target"]),
    E("move", {"target": ref("Selector"), "to": {"enum": [
        "chosenSpace", "randomSpaceHere", "anotherLocation", "left", "right", "anySpaceSwap",
        "randomSpace", "randomFreeHere"]}, "includeFaceDown": BOOL}, ["target", "to"]),
    E("returnToHand", {"target": ref("Selector"), "andAcross": BOOL}, ["target"]),
    E("transform", {"target": ref("Selector"), "into": STR, "copyOf": ref("Selector")}, ["target"]),
    E("mana", {"amount": INT, "when": {"enum": ["now", "nextRound", "permanent"]}, "player": PLAYER}, ["amount", "when"]),
    E("repeat", {"what": {"enum": ["eventAbility", "nextSpell"]}}, ["what"]),
    E("shuffleIntoDeck", {"card": STR, "count": POS, "player": PLAYER}, ["card", "count", "player"]),
    E("ruinLocation", {"target": ref("Selector")}, ["target"]),
    E("destroyDeck", {"player": PLAYER}, ["player"]),
    E("cast", {"card": STR}, ["card"]),
    E("choose", {"options": {"type": "array", "minItems": 2, "items": {"type": "array", "items": ref("Effect"), "minItems": 1}}}, ["options"]),
    E("if", {"cond": ref("Condition"), "then": {"type": "array", "items": ref("Effect")},
             "else": {"type": "array", "items": ref("Effect")}}, ["cond", "then"]),
    E("emblem", {"ability": ref("Ability"), "until": {"enum": ["endOfRound", "endOfGame"]}}, ["ability", "until"]),
    E("chance", {"percent": {"type": "integer", "minimum": 1, "maximum": 99}, "do": {"type": "array", "items": ref("Effect")}}, ["percent", "do"]),
    E("delayed", {"at": {"enum": ["beforeCombatNextRound", "beforeCombat", "startOfRound"]},
                  "do": {"type": "array", "items": ref("Effect")}}, ["at", "do"]),
]

CONDITIONS = [
    tagged("is", "onMiddleSpace"),
    tagged("is", "enemyPlayedHereThisRound"),
    tagged("is", "didNotPlayHereThisRound", {"player": PLAYER}),
    tagged("is", "inHand"),
    tagged("is", "targetSurvived"),
    tagged("is", "boundMatches", {"ref": STR, "filter": ref("Filter")}, ["ref", "filter"]),
    tagged("is", "exists", {"what": ref("Selector")}, ["what"]),
    tagged("is", "notInHand", {"card": STR}, ["card"]),
    tagged("is", "winningHere"),
    tagged("is", "losingHere"),
    tagged("is", "anyMovedThisRound"),
    tagged("is", "enemyPlayedHerePresent"),
]

# Trigger events. `side`/`scope`/`filter` narrow the event's subject.
SUBJ = {"side": SIDE, "scope": SCOPE, "filter": ref("Filter"), "player": PLAYER}
TRIGGERS = [tagged("event", e) for e in [
    "reveal", "cast", "death", "discarded", "damaged", "kill",
    "attack", "damagesBarrier", "beforeCombat", "afterCombat", "roundStart",
    "enterFromGraveyard", "deathOrDiscarded", "wouldBeDrawn",
]] + [tagged("event", e, SUBJ) for e in [
    "played", "spellPlayed", "discard", "entersHand", "entersPlay", "summoned",
    "barrierDamaged", "healed", "allyAbility", "firstDiscardEachRound", "filled",
    "survivedDamage", "moved", "returnedToHand",
]] + [tagged("event", "atRound", {"round": POS}, ["round"])]

MODIFIERS = [
    tagged("mod", "cost", {"cards": ref("Filter"), "delta": INT, "setTo": NAT, "player": PLAYER, "round": POS, "thisRound": BOOL}),
    tagged("mod", "damageMultiplier", {"factor": POS, "from": SIDE, "scope": SCOPE}, ["factor"]),
    tagged("mod", "traits", {"target": ref("Selector"), "traits": ref("Traits")}, ["target", "traits"]),
    tagged("mod", "stats", {"target": ref("Selector"), "power": INT, "health": INT,
                            "powerAmount": ref("Amount"), "healthAmount": ref("Amount"),
                            "powerEqualsHealth": BOOL}, ["target"]),
    tagged("mod", "suppress", {"abilities": {"type": "array", "items": {"enum": ["reveal", "death", "rebirth", "discard"]}},
                               "scope": SCOPE}, ["abilities", "scope"]),
    tagged("mod", "repeatAbilities", {"abilities": {"enum": ["reveal", "death"]}, "scope": SCOPE}, ["abilities", "scope"]),
    tagged("mod", "redirectBarrierDamage", {"from": {"enum": ["spellOrAbility"]}}, ["from"]),
    tagged("mod", "healBecomesDamage", {"side": SIDE}, ["side"]),
    tagged("mod", "keepMana"),
    tagged("mod", "barrierRespawn", {"health": POS}, ["health"]),
    tagged("mod", "removeAbilities", {"scope": SCOPE}, ["scope"]),
    tagged("mod", "acrossHasTraits", {"traits": ref("Traits")}, ["traits"]),
    tagged("mod", "repeatFirstSpellEachRound"),
    tagged("mod", "preventDamage", {"from": SIDE, "filter": ref("Filter")}),
]

ABILITY = {"oneOf": [
    obj({"on": ref("Trigger"), "do": {"type": "array", "items": ref("Effect"), "minItems": 1},
         "if": ref("Condition"), "zone": {"enum": ["field", "hand", "graveyard", "deck"]},
         "firstOnly": BOOL, "oncePerRound": BOOL, "printed": STR},
        ["on", "do", "printed"]),
    obj({"static": ref("Modifier"), "printed": STR}, ["static", "printed"]),
]}

CARD = obj({
    "id": {"type": "string", "pattern": "^[a-z0-9-]+$"},
    "name": STR,
    "kind": {"enum": ["unit", "spell"]},
    "token": BOOL,
    "legendary": BOOL,
    "cost": NAT,
    "power": NAT,
    "health": POS,
    "alignment": {"enum": ["good", "evil", "neutral"]},
    "text": {"type": "string"},
    "traits": ref("Traits"),
    "abilities": {"type": "array", "items": ref("Ability")},
    "gameStart": obj({"do": {"type": "array", "items": ref("Effect"), "minItems": 1}, "printed": STR}, ["do", "printed"]),
    "spell": obj({"do": {"type": "array", "items": ref("Effect"), "minItems": 1}, "printed": STR}, ["do", "printed"]),
    "uncastable": BOOL,
    "moveEachRound": BOOL,
    "gameId": STR,
    "patch": STR,
}, ["id", "name", "kind", "cost", "alignment", "text"],
    allOf=[
        {"if": {"properties": {"kind": {"const": "unit"}}},
         "then": {"required": ["power", "health"], "not": {"required": ["spell"]}}},
        {"if": {"properties": {"kind": {"const": "spell"}}},
         "then": {"not": {"anyOf": [{"required": ["power"]}, {"required": ["health"]}]}}},
        # A castable spell carries its effect; only an `uncastable` one (Pumpkin) may omit it.
        {"if": {"properties": {"kind": {"const": "spell"}}, "not": {"required": ["uncastable"]}},
         "then": {"required": ["spell"]}},
        {"if": {"required": ["uncastable"]}, "then": {"properties": {"uncastable": {"const": True}}, "not": {"required": ["spell"]}}},
    ])

LOCATION = obj({
    "id": {"type": "string", "pattern": "^[a-z0-9-]+$"},
    "name": STR,
    "text": {"type": "string"},
    "rarity": {"enum": ["common", "rare", "veryRare", "ultraRare", "unknown"]},
    "inRankedPool": BOOL,
    "abilities": {"type": "array", "items": ref("Ability"), "minItems": 1},
    "patch": STR,
}, ["id", "name", "text", "rarity", "abilities"])

SCHEMA = {
    "$schema": "https://json-schema.org/draft/2020-12/schema",
    "$id": "https://github.com/melnce/kestrel/schema/cards.schema.json",
    "title": "Origins TCG card or location",
    "oneOf": [ref("Card"), ref("Location")],
    "$defs": {
        "Card": CARD, "Location": LOCATION, "Traits": TRAITS, "Filter": FILTER,
        "Selector": SELECTOR, "Amount": AMOUNT, "Where": WHERE,
        "Effect": {"oneOf": EFFECTS}, "Condition": {"oneOf": CONDITIONS},
        "Trigger": {"oneOf": TRIGGERS}, "Modifier": {"oneOf": MODIFIERS},
        "Ability": ABILITY,
    },
}

if __name__ == "__main__":
    out = Path(__file__).resolve().parent.parent / "schema" / "cards.schema.json"
    out.write_text(json.dumps(SCHEMA, indent=1) + "\n")
    print(out)
