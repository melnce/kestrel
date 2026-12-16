# Origins TCG rulebook (engine synthesis)

Game version: Early Access 0.9.1 (2026-12-16). This is the rule set the engine implements. Every rule carries its source tag. Where the sources are silent, the rule is marked **ASSUMED** and listed under [Open questions](#open-questions): the engine implements the assumption behind a named switch, so a later ruling changes one place.

Source tags:

- **[C]** Chris, owner ruling (2026-12-13 unless dated otherwise; see `owner-rulings.md`)
- **[S]** Koin Games on Steam (patch notes, store page; `origins-data/raw/steam_news_app4429430.json`)
- **[W]** originstcg.wiki beginners guide
- **[M]** OriginsMeta (cards, locations, guides)
- **[T]** printed card or location text (`origins-data/cards.json`, `locations.json`)

Adjudication order: owner ruling > Koin (Steam, Discord) > printed text > fan sites.

## 1. Components

1.1 Each player has a deck of 25 cards: 1 Legendary and 12 different non-Legendary cards, two copies each. [W][M]
1.2 Card types: **unit** (character with ⚔️ Power and ❤️ Health), **spell**, and **tokens** (units or spells created by effects, never in a decklist). [T]
1.3 Alignment: Good, Evil or Neutral. Cards refer to "Good characters" and "Evil characters". [T]
1.4 The deck is an unordered multiset unless a card refers to its top (Davy Crockett: "the top character of your deck"). ASSUMED: "top character" = a uniformly random character in the deck, because the deck is shuffled and hidden (switch `deck_top = random`). [A1]

## 2. Board

2.1 Three locations (lanes), left to right: L0, L1, L2. [W]
2.2 Each player has three spaces per location, left to right: 9 spaces per player. [W]
2.3 Spaces face each other: a player's space *i* at a location is **across from** the opponent's space *i* at that location. ASSUMED: a player's left-to-right order is the same as the opponent's as seen on screen (space 0 faces space 0). [A2]
2.4 Each player has one barrier per location. [W]

## 3. Barriers and winning

3.1 A barrier starts at 20 HP. [W][C]
3.2 When a barrier reaches 0 HP it is destroyed and immediately respawns at 40 HP, also mid-combat; Broken Gate makes it 10. [C][T]
3.3 Damage beyond what destroys a barrier is lost. Each hit is separate: a Snipe hit and a Power hit are two hits. [C]
3.4 A player loses when two of their barriers have been destroyed (two original barriers in different lanes, or an original barrier and then its respawn). [C]
3.5 ASSUMED: if both players reach their second destruction in the same event, the game is a draw (switch `simultaneous_loss = draw`). [A3]
3.6 Healing a barrier never raises it above its current maximum (20, or 40/10 after a respawn). ASSUMED. [A4]

## 4. Game start

4.1 Round-1 priority is a uniform random coin flip; the other player gets no compensation. [C]
4.2 Each player draws 4 cards and may mulligan: swap any subset once for random cards from the deck. [W][S: "how many cards your opponent replaced"] ASSUMED: swapped cards return to the deck before the replacements are drawn (switch `mulligan_return = before`). [A5]
4.3 Each Legendary's **Game Start** power resolves once at the start of round 1 (adds a card to hand, summons tokens). [W][T] ASSUMED: priority player's Game Start first. [A6]

## 5. Round structure

Each round runs these steps in order.

5.1 **Start of round.** Increase round number. Maximum mana +1 (2 in round 1, cap 10); refill mana. [W] With Mana Battery revealed, unspent mana from last round carries over. [C] Reveal the location for this round: L0 in round 1, L1 in round 2, L2 in round 3; unrevealed locations have no effect. [M][C] Start-of-round abilities and location effects resolve (Sherwood Forest, Sultan's Court, Spellbook). ASSUMED: in priority order. [A7]
5.2 **Draw.** Each player draws 1 card. [C] Hand limit 10: a card that would enter a full hand vanishes; it is not discarded, and discard triggers do not fire. [C] An empty deck deals fatigue instead: 1 damage to each of that player's barriers, then 2, 3, ... on later empty draws. [C]
5.3 **Plan.** Both players secretly choose an ordered list of plays: a unit onto an empty own space (any revealed or unrevealed location), a spell with its targets, and Move actions for units that can move. Total cost ≤ available mana. [W] Move actions are instant and must come before any unit or spell in the list: a planned Move relocates that unit immediately for later plays in the same plan (the old space is free; the destination is taken; later targets and placements see the unit at its new space). The opponent does not see those Moves until reveal. [C 2026-12-14] ASSUMED: a player may target or place only onto spaces empty at plan time (including spaces their own planned Moves have vacated); a planned unit whose space is filled when it resolves goes to a random empty own space at that location, or fizzles back to hand if none. [A8]
5.4 **Reveal.** At the start of reveal, all planned Moves of both players resolve first (priority player's Moves, then the other's, each in plan order), before face-down marks and before any card. [C 2026-12-14] Then the priority player resolves their remaining (card) list first, then the other player. Within a list, card plays resolve in the order they were planned. [W][C] Each play: pay, enter (or cast), then its On Reveal abilities, then reactions to it. Character targets are tracked by the character, not by space: if that character moved before the play resolved, the play still hits it. A play whose target is gone (destroyed, returned to hand, or replaced by a new uid) fizzles; its mana is spent. It never hits a different character that later occupied the original space. [C][W]
5.4a **Face-down planned characters.** At the start of reveal, every planned character of both players sits face-down on its destination space. A face-down card occupies that space: summons, moves, and random spawns may not use it. It counts as a character of its owner for `count` / "for each … here" / `filled` / `exists` selectors of the matching side and scope. Face-down cards have no alignment, cost, name, stats, or abilities: they cannot be targeted, damaged, buffed, moved, or destroyed, and a count with a filter on alignment, cost, or name does not include them. Combat and Defender ignore them. When that play resolves the character enters as a normal unit and the face-down mark is removed; if the play fizzles the mark is removed. A play whose own space was taken by a summon before it resolves still uses A8. ASSUMED. [A38] [C]
5.4b **Targeting a unit planned earlier in the same plan.** A character target chosen on an own space that holds a unit planned earlier in the same plan refers to the character that play puts into play. Once that unit enters, the target tracks it by uid like any other character target (so A8 relocation to another space at that location still hits it). If that planned unit fizzles (not played, back to hand, no space), or is gone by the time the later play resolves, the later play's target fizzles, as today. ASSUMED. [A39]
5.5 **Combat.** One continuous wave, location by location, left to right; within a location, space 0 to 2. [W][S] See section 7.
5.6 **End of round.** After-combat abilities and location effects (Big Bad Wolf, Burnturn Arena, Conveyor Belt, The Hill). Cards marked to discard before combat (Impundulu, Sultan's Court, King Shahryar) and Temporary cards that were not played are discarded after both reveals and before 5.5, through discard (on-discard triggers fire). [C 2026-12-16][T][W] Priority passes to the other player.

There is no round cap; a planning timer exists but does not bind the bot. [C]

## 6. Damage, death and states

6.1 Damage on characters persists between rounds until healed. [W]
6.2 A character at 0 Health dies after the event that damaged it finishes. ASSUMED: deaths are checked after each hit, before the next attacker. [A9]
6.3 **Deathtouch**: any damage it deals to a character destroys that character. [T]
6.4 **Shield**: prevents the next damage to that character, then is removed. [W] ASSUMED: Shield prevents the whole of one damage event. [A10]
6.5 **Stun**: the character skips its next attack. [W]
6.6 **Rebirth**: when it dies, it returns on the same space at 1 Health, keeping Power buffs; the missing Health counts as damage, so it can be healed back up to its max; it loses Rebirth. [M] Count Orlok stops On Death and Rebirth while he is in play. [T]
6.7 **Transform**: the character becomes the new card on the same space, with the new card's printed stats, traits and abilities, no buffs and no damage; it does not trigger On Reveal or `entersPlay`. In hand, the card is replaced by the new card. ASSUMED. [A26] [W]
6.7a **Copy** (`copyOf`): the copy is the source card with the source's current power, max health and traits (buffs included) but undamaged; it does not trigger the source's On Reveal unless the effect says so. ASSUMED. [A27]
6.8 Stat buffs persist through graveyard, hand and deck; Shield and Double Attack grants do not. [M: roadmap AMA] ASSUMED applies to 0.9. [A11]
6.9 Stat layering: printed stats, then permanent buffs, then continuous static `stats` modifiers, then end-of-round buffs; `powerEqualsHealth` applies last and sets Power to current Health (max Health minus damage on the unit). Cost modifiers cannot reduce a cost below 0. Static modifiers are recomputed from the current board and switch off when their source dies, is suppressed/silenced, or its location is ruined or unrevealed. ASSUMED. [A32] Owner ruling 2026-12-15.
6.10 `removeAbilities` and `suppress` remove triggered and static abilities and keyword traits printed on the card, but not buffs or traits granted by other effects. ASSUMED. [A33]
6.11 Once a card loses all its abilities, they stay gone, even if it returns to hand, deck, or graveyard, and when it is played or summoned again. This includes Van Helsing's Holy Water and standing at a revealed Anti-Magic Vault (the unit is marked at that moment; leaving the Vault does not restore abilities). Stat buffs and damage are not kept off the board; tokens that leave play still vanish. [S: Steam v0.9.1 patch notes, 2026-12-16]

## 7. Combat

7.1 Each location, left to right; within a location, space 0 to 2. At each space pair, each side's character attacks the character across from it. [W][S]
7.2 ASSUMED: the two characters of a space pair strike simultaneously; **First Strike** strikes first and, if the defender dies, takes no return damage. [A12] Both hits of a simultaneous pair are read before either lands; a trigger from one hit (e.g. Wicked Witch's survive move) does not cancel the other.
7.3 A blocked attack deals its full Power to the blocker; nothing reaches the barrier. [C]
7.4 An attack with no character across hits that lane's barrier for its Power. [W][C]
7.5 **Trample**: damage beyond the blocker's remaining Health hits the barrier. [C][M]
7.6 **Snipe N**: deals N to the barrier even when blocked; when unblocked it deals N plus its Power, as two hits. [C]
7.7 **Double Attack**: attacks twice. ASSUMED: the second attack follows immediately after the first. [A13]
7.8 **Defender**: takes attacks that would otherwise hit the barrier at its location (nothing across); the leftmost non-stunned Defender first. An attack with a character across hits that character. A Defender that tanks an attack deals damage back to the attacker like a normal blocker. [C] [A14]
7.9 Location modifiers apply to combat at their location only (Amplifying Amphitheatre, Bell Witch "here", The Colosseum). [T]

## 8. Movement

8.1 **Move** and **Movable**: the character may move once per round during planning, as an instant planned action costing 0 mana, to any empty own space. Moves in a plan must come before any unit or spell; they take effect immediately for later plays in that plan, and at reveal they resolve before face-down marks and any card. [S 0.9: Movable is the new keyword for Move] [C 2026-12-14] ASSUMED: same location or another, and Dorothy's "I can Move each round" is the same right. [A15]
8.2 Move effects (Twister Toss, Magic Carpet, Conveyor Belt, Flying Monkey, En Passant) are effects, not the Move keyword. A move onto an occupied space swaps when the text says so; otherwise it fails. [T] ASSUMED for non-swap texts. [A16] If the move does not happen (destination occupied or face-down, or the ally gone), a later effect that selects the moved unit via a move `as` binding finds nothing and does nothing: En Passant deals damage from the destination only if the ally actually moved there. [C 2026-12-14]
8.3 "Moved this round/game" counts every move from any source. [M]

## 9. Random choices

9.1 Every "random" choice is uniform over the legal options at that moment (a random space = an empty space, not occupied by a unit or a face-down planned character; a random target = a legal target). A random summon with no empty space fails. [C] [A38] Location draws use rarity weights that Koin has not published; the engine takes them as data. [C][M]
9.2 `chance` rolls with the game's seeded RNG (deterministic). ASSUMED. [A28]

## 10. Timing

10.1 Triggered abilities fire in this order: the event's own card first, then the active player's other cards left to right by location and space, then the opponent's. ASSUMED. [A17]
10.2 Repeat effects (Mulan, Queen of Hearts, Mirror Dimension, Burial Grounds, Merlin) resolve the repeat right after the original. [T]
10.3 A location's "you" is each player. `firstOnly` on a location ability with `side: any` (e.g. "The first character you play here") fires once per player. `filled` + `firstOnly` ("The first player to fill this location") fires once in total. ASSUMED. [A20]
10.4 `damaged` / "When I'm damaged" / "When I take damage" fires even if that damage kills the unit. ASSUMED. [A21]
10.5 `played` fires when a card is played from hand, not when it is summoned. `entersPlay` includes summons. `summoned` fires when an effect puts a character into play (tokens, Dr. Frank, Necromancer, Aladdin, Rebirth, …), not when it is played from hand. ASSUMED. [A22]
10.17 While a Sandman is in play on your side, any of your spells whose printed cost is 1 or more cannot cost less than 1 after all reductions (Sandman's own, other units, hand cost deltas, Legendary discounts). A spell whose printed cost is 0 stays 0. The opponent's spells are not affected. ASSUMED. [A41]
10.18 Enchanted Forest: "a random keyword" is uniform among the nine listed; Snipe means Snipe 1; a keyword the unit already has may be rolled again (no reroll). ASSUMED. [A42]
10.19 Nottingham Battlements: the first character each player plays from hand here (after the location is revealed) gets Snipe 2; if it already has Snipe N it ends with Snipe max(N, 2). ASSUMED. [A43]
10.6 `beforeCombat` fires after both players' reveals, before combat, in priority order (same order as A7). ASSUMED. [A23]
10.7 Discarding from a full-hand overdraw is not a discard: the card evaporates and on-discard triggers do not fire. [C] Recorded here as [A24].
10.8 `winningHere` is true for the player whose barrier in that lane has strictly more current HP than the opponent's; a tie means nobody is winning. Owner ruling 2026-12-16. [A25] [C]
10.9 `cast` resolves a spell without paying mana and without it being "played" (no `spellPlayed` triggers) unless the schema says otherwise. ASSUMED. [A29]
10.10 **Ruin a location**: the location loses all its abilities for the rest of the game. ASSUMED. [A30]
10.11 `delayed.at: beforeCombat` discards (or otherwise runs) in the same round, after both reveals and before combat. `beforeCombatNextRound` is the following round. ASSUMED. [A31]
10.12 `thisRound` on a location cost modifier applies only during the round that location is revealed (L0 round 1, L1 round 2, L2 round 3). ASSUMED. [A34]
10.13 Unit- and emblem-sourced `repeatAbilities` repeat the controller's allied abilities; location-sourced ones repeat every matching ability in scope. Repeats skip `firstOnly`/`oncePerRound` gates. ASSUMED. [A35]
10.14 `healBecomesDamage` replaces a heal on a matching side (relative to the source) with that much damage. ASSUMED. [A36]
10.15 `setTo` on a cost modifier replaces the cost after other deltas have been applied. ASSUMED. [A37]
10.16 Temporary cards not played are discarded before combat together with "discard before combat" cards, after both reveals and before `beforeCombat` (A23). They go through discard, so on-discard triggers fire; they are not silently removed at end of round. Source: in-game Temporary tooltip ("This will be discarded before combat if it is not played"); owner ruling 2026-12-16. [A40] [C]

## Open questions

The engine code marks each assumption with its id (A1, A2, ...), so changing one is a local edit. A Tracker log or a Koin ruling settles them; ask Chris only if neither does.

| id | question | engine default |
|---|---|---|
| A1 | What is "the top character of your deck"? | random character in deck |
| A2 | Which space faces which? | space i faces space i |
| A3 | Simultaneous second barrier loss? | draw |
| A4 | Barrier heal cap | current max (20/40/10) |
| A5 | Mulligan return timing | before redraw |
| A6 | Game Start order | priority player first |
| A7 | Start-of-round effects order | priority player first |
| A8 | Planned unit's space filled before it resolves | random empty space there, else back to hand |
| A9 | When deaths are checked in combat | after each space's strikes (both sides' hits at one space land together) |
| A10 | Shield scope | whole of one damage event |
| A11 | Buff persistence in 0.9 | buffs persist, Shield/Double Attack do not |
| A12 | Simultaneous strikes; First Strike | simultaneous; First Strike first |
| A13 | Double Attack timing | second attack right after first |
| A14 | Which Defender defends | Defender takes attacks that would otherwise hit the barrier at its location (nothing across); the leftmost non-stunned Defender first. An attack with a character across hits that character. A Defender that tanks an attack deals damage back to the attacker like a normal blocker. |
| A15 | Move: where to, and cost | once per round, 0 mana, any empty own space; instant, before any card in the plan (owner ruling 2026-12-14) |
| A16 | Move effect onto an occupied space without "swap" | fails; move `as` bind is inserted only if the unit actually moved (owner 2026-12-14) |
| A17 | Trigger order | event card, then active player's L→R, then opponent's |
| A18 | Is there a draw in round 1? | yes: 4 opening cards, then 1 drawn in round 1 |
| A19 | How long does Stun last? | through the next combat; a Stun applied during combat after the unit's attack ends with that combat |
| A20 | Location "you" / `firstOnly` | per player for `played` + `side: any`; once total for `filled` |
| A21 | Does `damaged` fire if the damage kills the unit? | yes |
| A22 | `played` vs `entersPlay` vs `summoned` | `played` = from hand; `entersPlay` includes summons; `summoned` = effect put-into-play only |
| A23 | When does `beforeCombat` fire? | after both reveals, before combat, priority order |
| A24 | Is overdraw a discard? | no: the card evaporates; no on-discard triggers |
| A25 | What is `winningHere`? | strictly more current barrier HP in that lane; tie = nobody (owner ruling 2026-12-16) |
| A26 | Transform | printed stats/traits/abilities of the new card; no buffs, no damage; no On Reveal / `entersPlay`; in hand, replace the card |
| A27 | Copy (`copyOf`) | source's current power, max health and traits, undamaged; no On Reveal unless the effect says so |
| A28 | How does `chance` roll? | the game's seeded RNG (`rng.chance`) |
| A29 | `cast` | no mana, not "played" (no `spellPlayed`) |
| A30 | Ruin a location | it loses all abilities for the rest of the game |
| A31 | `delayed.at: beforeCombat` | same round, after reveals, before combat |
| A32 | Stat / cost layering | printed → permanent buffs → static stats → end-of-round; `powerEqualsHealth` last (current Health); cost ≥ 0 |
| A33 | `removeAbilities` / `suppress` | strip printed triggered/static abilities and printed keyword traits; grants stay |
| A34 | Location `thisRound` cost | only the round that location is revealed |
| A35 | `repeatAbilities` who | unit/emblem: controller's allies; location: both; repeats skip gates |
| A36 | `healBecomesDamage` | replace the heal amount with damage to that target |
| A37 | Cost `setTo` vs delta | deltas first, then `setTo` replaces |
| A38 | Face-down planned characters during reveal | occupy their spaces and count for unfiltered `count`/`exists`/`filled`; cannot be targeted, damaged, buffed, moved, or destroyed; no alignment/cost/name for filters |
| A39 | Character target on an own space reserved by an earlier planned unit | refers to that unit once it enters; tracks by uid (A8); fizzles if the unit never enters or is gone |
| A40 | Temporary cards not played | discarded before combat with "discard before combat" cards; on-discard triggers fire (in-game tooltip; owner 2026-12-16) |
| A41 | Sandman spell cost floor | own spells with printed cost ≥ 1 cannot go below 1 while an unsilenced own Sandman is in play; printed 0 stays 0; opponent unaffected |
| A42 | Enchanted Forest random keyword | uniform among the 9; Snipe = Snipe 1; no reroll if already has the keyword |
| A43 | Nottingham Battlements Snipe 2 | first play from hand per player; existing Snipe N becomes max(N, 2) |
