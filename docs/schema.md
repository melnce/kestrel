# Card schema

`schema/cards.schema.json` is generated from `tools/gen_schema.py`. It follows the same principles as the Shadowverse engine's schema:

- **Closed.** Every object has `additionalProperties: false`, and every union is a `oneOf` with a `const` discriminator (`op`, `event`, `mod`, `is`). An effect has exactly one way to be written.
- **Facts vs structure.** Cost, Power, Health and text come from the card data file. Authored files repeat them, and `tools/validate.py` fails on any mismatch. Authored files add the structure: traits, abilities, Game Start and spell effects.
- **`printed`.** Every ability, spell body and Game Start carries the printed sentence it implements. The validator checks it is a whitespace-normalised substring of the card text (for Game Start, of the data file's Legendary power).

## Shape

```
Card     { id, name, kind: unit|spell, token?, legendary?, cost, power?, health?, alignment, text,
           traits?, abilities?: [Ability], spell?: {do, printed}, gameStart?: {do, printed}, uncastable? }
Location { id, name, text, rarity, abilities: [Ability] }
Ability  = { on: Trigger, do: [Effect], if?, zone?, firstOnly?, oncePerRound?, printed }
         | { static: Modifier, printed }
Traits   { firstStrike, doubleAttack, trample, deathtouch, defender, shield, rebirth, movable, stun, snipe: N, temporary }
Selector { pick, side, of, zone|zones, scope|atRef, filter, count, by, ref, as? }
```

- `pick` is one of: `self`, `across`, `chosen` (a target chosen at plan time), `random`, `all`, `lowest`, `highest`, `bound`, `eventSubject`, `leftmost`, `rightmost`, `top`, `allExceptHighest`.
- `scope` is relative to the card that owns the ability (`here` = its location). `atRef` scopes to the location of a bound value (Searing Light's "there").
- Effects bind their result with `as`; later effects read it with `{pick: "bound", ref}`.
- `damage.source` may carry `as` to bind the damage source (Blow the House Down: the chosen ally deals the damage).

## Constructs and the cards that need them

| construct | cards |
|---|---|
| `if onMiddleSpace` | Bagheera |
| `choose` | Frog Prince, Magic Carpet, Van Helsing's Tools |
| `move` `to: rightCrossing` | Conveyor Belt (like `right`, but the last space may enter the next location's leftmost space) |
| `delayed beforeCombat` (same round) | King Shahryar, Sultan's Court |
| `delayed beforeCombatNextRound` | Impundulu |
| `emblem` (an effect lasting the round or the game) | Reflection, Spellbook |
| `chance` | Bandersnatch Burrow |
| `mod repeatAbilities` | Mulan, Queen of Hearts, Mirror Dimension, Burial Grounds |
| `mod suppress` | Count Orlok, Morgiana |
| `mod redirectBarrierDamage` | Boitata |
| `mod healBecomesDamage` | Puck |
| `mod acrossHasTraits` | Red Knight |
| `mod stats powerEqualsHealth` | Foot Race |
| `counter alliesMovedThisGame` | Dorothy |
| `event wouldBeDrawn` + `uncastable` | Pumpkin |
| `event filled` + `firstOnly` | Knowledge Vault, Overloaded Circuit |
| `is winningHere` | Treasure Cave |
| `pick allExceptHighest` | The Hill |
| `zone hand` / `zone graveyard` abilities | Jekyll, Hyde, Dracula, Koschei, Underworld Flare |

I read all 142 live collectibles, 22 tokens and 66 locations, and each one maps onto the schema. The 33 example objects exercise every construct marked above except `emblem`, `chance`, `filled`, `winningHere` and `allExceptHighest`, which get their own example cards in O1.

## Known gaps (rules, not schema)

- **"Ruin this location"** (Mothman): no source defines it. Assumed [A30]: the location loses its effect for the rest of the game.
- **Mary's "Little Lambs everywhere"**: authored with `zones: [field, hand, deck, graveyard]`. Not checked in the client.
- Location rarity is `unknown` for all but Sherwood Forest (Rare). Spawn weights are data, to be estimated from match logs.
