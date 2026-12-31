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
3.4 A player loses when two of their barriers have been destroyed (two original barriers in different lanes, or an original barrier and then its respawn). [C] The destruction that loses the game does not respawn: that barrier stays at 0 HP (excess lost) and takes no further damage or healing. Owner ruling 2026-12-18.
3.5 ASSUMED: if both players reach their second destruction in the same event, the game is a draw (switch `simultaneous_loss = draw`). [A3]
3.6 Healing a barrier never raises it above its current maximum (20, or 40/10 after a respawn). ASSUMED. [A4]

## 4. Game start

4.1 Round-1 priority is a uniform random coin flip; the other player gets no compensation. [C]
4.2 Each player draws 4 cards and may mulligan: swap any subset once for random cards from the deck. [W][S: "how many cards your opponent replaced"] The replacements are drawn first, then the swapped cards are shuffled back into the deck, so a swapped card cannot be redrawn (Hearthstone/LoR style; owner ruling 2026-12-20). [live client 2026-12-23] [A5]
4.3 Each Legendary's **Game Start** power resolves once at the start of round 1 (adds a card to hand, summons tokens). [W][T] ASSUMED: priority player's Game Start first. [A6]

## 5. Round structure

Each round runs these steps in order.

5.1 **Start of round.** Increase round number. Maximum mana +1 (2 in round 1, cap 10); refill mana. [W] With Mana Battery revealed, unspent mana from last round carries over. [C] Reveal the location for this round: L0 in round 1, L1 in round 2, L2 in round 3; unrevealed locations have no effect. [M][C] Start-of-round abilities and location effects resolve (Sherwood Forest, Sultan's Court, Spellbook). ASSUMED: in priority order. [A7]
5.2 **Draw.** Each player draws 1 card. [C] Hand limit 10: a card that would enter a full hand vanishes; it is not discarded, and discard triggers do not fire. [C] An empty deck deals fatigue instead: 1 damage to each of that player's barriers, then 2, 3, ... on later empty draws. [C] New cards (draws, named adds, returns from play, mulligan replacements) enter on the left of the hand; cards already in hand stay to their right. "Your rightmost card" is the oldest card still in hand. [live client 2026-12-23] [A72]
5.3 **Plan.** Both players secretly choose an ordered list of plays: a unit onto an empty own space (any revealed or unrevealed location), a spell with its targets, and Move actions for units that can move. Total cost ≤ available mana. [W] Move actions are instant and must come before any unit or spell in the list: a planned Move relocates that unit immediately for later plays in the same plan (the old space is free; the destination is taken; later targets and placements see the unit at its new space). The opponent does not see those Moves until reveal. [C 2026-12-14] ASSUMED: a player may place a unit only onto a space empty at plan time (including spaces their own planned Moves have vacated); a planned unit whose space is filled when it resolves goes to a random empty own space at that location, or fizzles back to hand if none (not `entersHand`; vanishes if the hand is full, A70). [A8] En Passant may target an occupied own space; if that space is not free when the spell resolves, the move (and its damage) fizzles and the spell is still spent. [C 2026-12-17]
5.4 **Reveal.** At the start of reveal, every planned character sits face-down on its destination (5.4a) and every accepted planned Unit and Spell of both players leaves the hand and pays its planning-time price (5.4c, A73). Then all planned Moves of both players resolve (priority player's Moves, then the other's, each in plan order), still before any card. [C 2026-12-14] A Move may complete a fill while another planned character is still face-down. [C 2026-12-21] Then the priority player resolves their remaining (card) list first, then the other player. Within a list, card plays resolve in the order they were planned. [W][C] Each play: enter (or cast), then its On Reveal abilities, then reactions to it. Costs were paid at planning and are not re-checked. While a character's own On Reveal abilities resolve, static modifiers from other sources (other units' auras, location statics, emblems) do not yet apply to that character; they apply as soon as its On Reveal has finished. Its own printed traits and its own statics apply as usual. Location trigger suppression is not a static on the unit and still applies. [C 2026-12-21] [A69] Character targets are tracked by the character, not by space: if that character moved before the play resolved, the play still hits it. A play whose target is gone (destroyed, returned to hand, or replaced by a new uid) fizzles; its mana is spent. It never hits a different character that later occupied the original space. [C][W]
5.4a **Face-down planned characters.** At the start of reveal, every planned character of both players sits face-down on its destination space. A face-down card occupies that space: summons, moves, and random spawns may not use it. It counts as a character of its owner for `count` / "for each … here" / `filled` / `exists` selectors of the matching side and scope. Face-down cards have no alignment, cost, name, stats, or abilities: they cannot be targeted, damaged, buffed, moved, or destroyed, and a count with a filter on alignment, cost, or name does not include them. Combat and Defender ignore them. The one exception: Jabberwock's On Reveal may pull an enemy face-down planned character to a free space at Jabberwock's location; the card stays face-down, the new space is occupied and the old one is free, and it is not a `moved` event (nothing reacts to a card that has not been revealed). [live client 2026-12-23] When that play resolves the character enters as a normal unit (at its current space) and the face-down mark is removed; if the play fizzles the mark is removed. A play whose own space was taken by a summon before it resolves still uses A8. Occupying for `filled` is owner-confirmed. [A38] [C 2026-12-21]
5.4b **Targeting a unit planned earlier in the same plan.** A character target chosen on an own space that holds a unit planned earlier in the same plan refers to the character that play puts into play. Once that unit enters, the target tracks it by uid like any other character target (so A8 relocation to another space at that location still hits it). If that planned unit fizzles (not played, back to hand, no space), or is gone by the time the later play resolves, the later play's target fizzles, as today. ASSUMED. [A39]
5.4c **Planned cards leave the hand.** At the start of reveal, after 5.4a face-down placement and before the first `filled` check or planned Move, every accepted planned Unit and Spell of both players leaves the hand (planned characters are already face-down on the board, A38; planned spells are set aside likewise) and pays the price `plan::validate` used to accept it. Costs are paid at planning and fixed there: nothing that happens during the reveal (Bass Reeves entering, own Sandman dying or entering, a cost location being ruined) changes that price, refunds mana, or sends the card back to hand for cost. [live client 2026-12-23] [A73] From then on they do not count toward the hand limit and cannot be discarded, buffed, re-costed, transformed, or selected as hand cards; hand conditions, counts, and "rightmost card" ignore them; their own `zone: hand` abilities do not listen. Mute and `hand_deltas` gained before reveal still apply when the play resolves. If a play fizzles (no free space at the location, A8), the card returns to the end of the hand and its prepaid price is refunded: that is not entering the hand (no `entersHand`). A full hand makes the returned card vanish with no discard triggers. A returned Temporary / discard-before-combat card is then discarded before combat as today. If the game ends mid-reveal, unresolved set-aside cards return to their hands; prepaid mana for those cards is not refunded. Cards already played this round cannot be discarded by Genie or Captain Ahab (owner 2026-12-23). ASSUMED (no official text found; follows from A38). [A70]
5.5 **Combat.** One continuous wave, location by location, left to right; within a location, space 0 to 2. [W][S] See section 7.
5.6 **End of round.** After-combat abilities and location effects (Big Bad Wolf, Burnturn Arena, Conveyor Belt, The Hill). Cards marked to discard before combat (Impundulu, Sultan's Court, King Shahryar) and Temporary cards that were not played are discarded after both reveals and before 5.5, through discard (on-discard triggers fire). [C 2026-12-16][T][W] Priority passes to the other player.

There is no round cap; a planning timer exists but does not bind the bot. [C]

## 6. Damage, death and states

6.1 Damage on characters persists between rounds until healed. [W]
6.2 A character at 0 Health dies after the event that damaged it finishes. ASSUMED: deaths are checked after each hit, before the next attacker. [A9]
6.2b When a `destroy` is followed by further effects in the same list, that character fully dies (leaves play, On Death with repeats, location death triggers, Rebirth, graveyard) before the next effect of the list. Later effects still use the destroyed card and its original location from that moment; they do not follow a Rebirth replacement. A `destroy` that is last in its list still dies after the play, as today. If no target was destroyed, later effects are unchanged. Combat deaths and damage are 6.2 / section 7, not this rule. [live client 2026-12-23] [A74]
6.3 **Deathtouch**: any damage it deals to a character destroys that character. [T]
6.4 **Shield**: prevents the next damage to that character, then is removed. [W] ASSUMED: Shield prevents the whole of one damage event. [A10]
6.5 **Stun**: the character skips its next attack. [W]
6.6 **Rebirth**: when it dies, it returns on the same space at 1 Health, keeping Power buffs; the missing Health counts as damage, so it can be healed back up to its max; it loses Rebirth. [M] Count Orlok stops On Death and Rebirth while he is in play. [T]
6.7 **Transform**: the character becomes the new card on the same space, with the new card's printed stats, traits and abilities, no buffs and no damage; it does not trigger On Reveal or `entersPlay`. In hand, the card is replaced by the new card. ASSUMED. [A26] [W]
6.7a **Copy** (`copyOf`): the copy is the source card with the source's current power, max health and traits (buffs included) but undamaged. A copy created by Cloning Lab or Reflecting Pool then triggers its own On Reveal after it enters (same path as a played character's On Reveal: suppression, muted/stripped, Mirror Dimension at the copy's location, A69). Several copies (Cloning Lab) resolve those On Reveals left to right in placement order; a copy that has died or left before its turn does not trigger. An Echo Cavern copy does **not** trigger On Reveal [seen in the live client 2026-12-23]. The copy is summoned, not played: no `played` event, it does not count as "played here this round", and it does not retrigger the location's copy ability. An On Reveal that needs a player-chosen target or space has no choice for the copy: that part does nothing (ASSUMED). Other copies (Tweedledum, Card Soldier, Off With Your Head!, Pied Piper, graveyard and deck summons, tokens) do not trigger On Reveal (ASSUMED). Cloning Lab and Reflecting Pool seen in the live client 2026-12-22. [A27]
6.8 Stat buffs persist through graveyard, hand and deck. Every character keeps its ⚔️ and ❤️ buffs when it returns to hand, whatever returns it. Shield and Double Attack grants do not persist. [C 2026-12-23][M: roadmap AMA] [live client 2026-12-23] [A11]
6.9 Stat layering: printed stats, then permanent buffs, then continuous static `stats` modifiers, then end-of-round buffs; `powerEqualsHealth` applies last and sets Power to current Health (max Health minus damage on the unit). Cost modifiers cannot reduce a cost below 0. Static modifiers are recomputed from the current board and switch off when their source dies, is suppressed/silenced, or its location is ruined or unrevealed. ASSUMED. [A32] Owner ruling 2026-12-15.
6.10 `removeAbilities` (Anti-Magic Vault, Holy Water, Prince Charming) removes triggered and static abilities and every keyword trait, printed or granted by other effects (Blessed Grounds, Defense Matrix, King Arthur, auras), including keywords granted while the unit is stripped. Stat buffs, damage and Stun stay; a granted Temporary stays. A stripped Shield does not absorb damage. [S: owner ruling 2026-12-20 (Shield Maiden vs Fairy Godmother at Anti-Magic Vault); no official source found] `suppress` (Count Orlok, Morgiana) only stops the named ability kinds. [A33]
6.11 Once a card loses all its abilities, they stay gone, even if it returns to hand, deck, or graveyard, and when it is played or summoned again. This includes Van Helsing's Holy Water and standing at a revealed Anti-Magic Vault (the unit is marked at that moment; leaving the Vault does not restore abilities). Stat buffs and damage are not kept off the board. Tokens that die or are discarded still leave no graveyard card; a token returned to hand goes to hand like any other character (A71). An effect that uses a discarded card's cost still uses that printed cost when the card is a token that vanishes (A75). [S: Steam v0.9.1 patch notes, 2026-12-16; token-return owner 2026-12-22]

## 7. Combat

7.1 Each location, left to right; within a location, space 0 to 2. At each space pair, each side's character attacks the character across from it. [W][S]
7.2 ASSUMED: the two characters of a space pair strike simultaneously; **First Strike** strikes first and, if the defender dies, takes no return damage. [A12] Both hits of a simultaneous pair are read before either lands; a trigger from one hit (e.g. Wicked Witch's survive move) does not cancel the other. **On Kill** (Huntsman, and any other `kill` trigger on a character) fires only if the killer itself still has more than 0 Health after that damage exchange. In a simultaneous trade where both die, On Kill does not fire. [A78] [game data 0.9.1]
7.3 A blocked attack deals its full Power to the blocker; nothing reaches the barrier. [C]
7.4 An attack with no character across hits that lane's barrier for its Power. [W][C]
7.5 **Trample**: damage beyond the blocker's remaining Health hits the barrier. [C][M] Where a location or card doubles damage (Amplifying Amphitheatre, Bell Witch), the overflow is not doubled a second time: 5 Power into a 2 Health blocker = 10 dealt, 8 to the barrier. A normal (unblocked) hit on a barrier is still doubled once. [A81] [game data 0.9.1]
7.6 **Snipe N**: deals N to the barrier even when blocked; when unblocked it deals N plus its Power, as two hits. [C]
7.7 **Double Attack**: attacks twice. ASSUMED: the second attack follows immediately after the first. [A13] Each attack, including the second, fires that character's attack triggers and location attack triggers immediately before it. If those triggers kill or doom the attacker, the remaining attack does not happen. [S: live client, Christmas Clash grand final game 2, 2026-12-20]
7.8 **Defender**: takes attacks that would otherwise hit the barrier at its location (nothing across); the leftmost non-stunned Defender first. An attack with a character across hits that character. A Defender that tanks an attack deals damage back to the attacker like a normal blocker. [C] [A14]
7.9 Location modifiers apply to combat at their location only (Amplifying Amphitheatre, Bell Witch "here", The Colosseum). [T]

## 8. Movement

8.1 **Move** and **Movable**: the character may move once per game per character during planning, as an instant planned action costing 0 mana, to any empty own space. Moves in a plan must come before any unit or spell; they take effect immediately for later plays in that plan, and at reveal they resolve before face-down marks and any card. [S 0.9: Movable is the new keyword for Move] [C 2026-12-14] Dorothy: once per round. [C 2026-12-18] Same location or another. [A15]
8.2 Move effects (Twister Toss, Magic Carpet, Conveyor Belt, Flying Monkey, En Passant) are effects, not the Move keyword. A move onto an occupied space swaps when the text says so; otherwise it fails. [T] ASSUMED for non-swap texts. [A16] En Passant may be planned onto an occupied own space; it fizzles unless that space is free when it resolves. [C 2026-12-17] If the move does not happen (destination occupied or face-down, or the ally gone), a later effect that selects the moved unit via a move `as` binding finds nothing and does nothing: En Passant deals damage from the destination only if the ally actually moved there. [C 2026-12-14]
8.3 "Moved this round/game" counts every move from any source. [M]

## 9. Random choices

9.1 Every "random" choice is uniform over the legal options at that moment (a random space = an empty space, not occupied by a unit or a face-down planned character; a random target = a legal target). A random summon with no empty space fails. [C] [A38] **A random space with a random location** is one uniform draw over all empty spaces of all allowed locations (not a location first, then a space there). `anotherRandom` is uniform over all empty spaces of the other locations. Several summons draw again each time over what is still empty. Where the text fixes a location (`here`, `each`, `eachOther`), a random space is still among that location's empty spaces. Move `anotherLocation` is already uniform over empty spaces of the other locations and is unchanged. Users of the flattened draw: Aladdin, Dr. Frank, It's Alive, Legion of the Dead (game start), Mowgli (`anotherRandom`), Necromancer, Reinforcements, Slime, Sorcerer's Apprentice, Three Blind Mice, Tweedledum (`anotherRandom`), Echo Cavern, Reflecting Pool, Sherwood Forest. [A80] [game data 0.9.1] Location draws: pick a rarity by weight among rarities that still have a location left in the remaining pool (common 530, rare 400, very rare 60, ultra rare 10), then a location of that rarity uniformly, without repeats inside a game. Unknown rarity counts as common. The default pool excludes locations with `inRankedPool: false`. ASSUMED. [A76] [game data 0.9.1]
9.2 `chance` rolls with the game's seeded RNG (deterministic). ASSUMED. [A28]

## 10. Timing

10.1 Triggered abilities fire in this order: the event's own card first, then the active player's other cards left to right by location and space, then the opponent's. ASSUMED. [A17]
10.2 Repeat effects (Mulan, Queen of Hearts, Mirror Dimension, Burial Grounds, Merlin) resolve the repeat right after the original. [T] A repeated On Reveal (Mulan, Reflection, Mirror Dimension, …) runs the whole ability again with the same chosen target or space. The second run checks legality again: a target that died, left, or no longer matches the filter gives nothing. Spell repeats (Merlin, Merlin's Prophecy) already clone the original play targets. [A79] [game data 0.9.1]
10.3 A location's "you" is each player. `firstOnly` on a location ability with `side: any` (e.g. "The first character you play here") fires once per player. `filled` + `firstOnly` ("The first player to fill this location") fires for the first player whose side becomes fully occupied at that location, however that happened: a play, a summon/token (including Legion-style "fill your board", Cloning Lab copies, rebirth), a planned Move during reveal, or any effect that moves a character there (Flying Monkey, Jabberwock, Wicked Witch, edge moves into the next location, and so on). Face-down planned characters count toward filled (A38). If both players fill at the same check-point, both get the effect (Overloaded Circuit deals 5 to both barriers there; Knowledge Vault: both draw); otherwise only the first player to fill gets it, once per game. If a side is already filled when the location is revealed, it fires at that moment (before planning and the round's draw), not at the start of the reveal phase. If both sides are full then, both get it. Afterwards the first-only rule applies as today. The bot plans after this moment, so the state it sees already contains the draw or damage. [A20] [game data 0.9.1] [C 2026-12-21 from live client, Christmas Clash SF G1]
10.4 `damaged` / "When I'm damaged" / "When I take damage" fires even if that damage kills the unit. ASSUMED. [A21]
10.5 `played` fires when a card is played from hand, not when it is summoned. `entersPlay` includes summons. `summoned` fires when an effect puts a character into play (tokens, Dr. Frank, Necromancer, Aladdin, Rebirth, …), not when it is played from hand. ASSUMED. [A22]
10.17 While a Sandman is in play on your side, any of your spells whose printed cost is 1 or more cannot cost less than 1 after all reductions (Sandman's own, other units, hand cost deltas, Legendary discounts). A spell whose printed cost is 0 stays 0. The opponent's spells are not affected. ASSUMED. [A41]
10.18 Enchanted Forest: "a random keyword" is uniform among those of the nine listed that the character does not already have (printed, granted, or from a static effect); Snipe means Snipe 1; Move is the `movable` keyword. If the character already has all nine, nothing happens. ASSUMED. [A42] [game data 0.9.1]
10.19 Nottingham Battlements: the first character each player plays from hand here (after the location is revealed) gets Snipe 2; if it already has Snipe N it ends with Snipe max(N, 2). ASSUMED. [A43]
10.6 `beforeCombat` fires after both players' reveals, before combat, in priority order (same order as A7). ASSUMED. [A23]
10.7 Discarding from a full-hand overdraw is not a discard: the card evaporates and on-discard triggers do not fire. [C] Recorded here as [A24].
10.8 `winningHere` ranks an intact original barrier (`respawned == false`) above a respawned one, whatever the HP numbers say (40/40 respawned vs 3/20 original: the original is winning). Only when both sides are in the same state (both original or both respawned) does strictly higher current HP win. Same state and equal HP: nobody is winning. Owner ruling 2026-12-16. [A25] [C]
10.9 `cast` resolves a spell without paying mana and without it being "played" (no `spellPlayed` triggers) unless the schema says otherwise. ASSUMED. [A29]
10.10 **Ruin a location**: the location loses all its abilities for the rest of the game. ASSUMED. [A30]
10.11 `delayed.at: beforeCombat` discards (or otherwise runs) in the same round, after both reveals and before combat. `beforeCombatNextRound` is the following round. ASSUMED. [A31]
10.12 `thisRound` on a location cost modifier applies only during the round that location is revealed (L0 round 1, L1 round 2, L2 round 3). ASSUMED. [A34]
10.13 Unit- and emblem-sourced `repeatAbilities` repeat the controller's allied abilities; location-sourced ones repeat every matching ability in scope. Repeats skip `firstOnly`/`oncePerRound` gates. ASSUMED. [A35]
10.14 `healBecomesDamage` replaces a heal on a matching side (relative to the source) with that much damage. ASSUMED. [A36]
10.15 `setTo` on a cost modifier replaces the cost after other deltas have been applied. ASSUMED. [A37]
10.16 Temporary cards not played are discarded before combat together with "discard before combat" cards, after both reveals and before `beforeCombat` (A23). They go through discard, so on-discard triggers fire; they are not silently removed at end of round. Source: in-game Temporary tooltip ("This will be discarded before combat if it is not played"); owner ruling 2026-12-16. [A40] [C]

10.20 **Phantom of the Opera** survive-damage move is the Wicked Witch survive-damage move to the right, including the 8.x edge-crossing rule into the next location if that space is free; otherwise no move. ASSUMED. [A44]
10.21 **Phantom's Mask** targets any character on either side and moves it to a uniformly random free space on its own side, any location except its current space (including other free spaces at the same location). No free space: nothing. Counts as a move. [live client 2026-12-23] [A45]
10.22 **Gargoyle** "here" is Gargoyle's location. "Enters play" is played, summoned, or put onto the board from another zone, either side, not Gargoyle itself. Moving in from another location does **not** count. 1 damage from Gargoyle as a unit source. ASSUMED. [A46] [game data 0.9.1]
10.23 **Balor** deals damage equal to its current ⚔️ to any enemy unit that moves (own Move, spell, Jabberwock, Phantom's Mask, crossing, …), after the move. Planning-time Moves trigger it when the move resolves. ASSUMED. [A47]
10.24 **Blue Knight** "losing here" means the opponent is `winningHere` at its location (A25): a broken original barrier is losing to an intact original regardless of HP, and otherwise strictly lower current HP. The +2⚔️/+2❤️ is a permanent buff checked each `beforeCombat`. Alignment Neutral (the game gives it no alignment). [A48] [game data 0.9.1]
10.25 **Moriarty**'s before-combat buff is true if any card (either side, anywhere) moved this round, even if that card later left play. Permanent buff per round it is true. ASSUMED. [A49]
10.25b **Little John** On Reveal +2⚔️/+2❤️ if the opponent's accepted plan put a character on this location this round (same start-of-reveal snapshot as Sherlock and Watson: face-down, dead, moved, or Jabberwock-pulled still count). [game data 0.9.1]
10.26 **Sherlock** On Reveal draws 2 if the opponent's accepted plan put a character on this location this round. Taken as a per-player, per-location snapshot at the start of reveal from accepted planned Unit plays (a Move is not a play). The enemy need not still be on the board: face-down, already revealed, dead, moved away, or pulled away by Jabberwock still count. Same snapshot as Little John and Watson. "A card enters your hand" is any draw, named add-to-hand, or return-to-hand, including the 2 it draws (so On Reveal → +2/+2). Overdrawn cards that vanish (hand full) do not count (A24). [A50] [game data 0.9.1]
10.27 **Watson** after combat draws 1 if the opponent's accepted plan did not put a character on this location this round (the start-of-reveal snapshot; a Move is not a play). [A51] [game data 0.9.1]
10.28 **Jabberwock** moves every enemy character that was played from hand this round (including those still face-down) to a uniformly random free space on its side at Jabberwock's location, rolled anew for each pulled card, in play order (priority order then play order, A7). Revealed ones of that player come before unrevealed ones by construction. Skipped if none free or already at Jabberwock's location. Revealed pulls count as moves; a face-down pull is not a `moved` event (A38) — the card slides face-down, stays face-down, and flips at its new space in the normal reveal order. From the pull on, the new space is occupied and the old one is free. When it flips, On Reveal, location abilities, `played_this_round`, `played` events and A8 all use the new location and space. A39 still binds later Chosen character targets of that player to the originally planned space. [live client 2026-12-23] [A52]
10.29 **Bass Reeves** is a static: the opponent's spells cost +2 while it is in play (stacks per copy). Applied before the minimum-cost floor of 0. [live client 2026-12-23] [A53]
10.30 **Cinderella** has +1⚔️/+1❤️ per character (either player's, tokens included) returned from play to a hand this game, counted even before she is played, global for both players. A token that then vanishes from a full hand still counts. Static while she is in play. ASSUMED. [A54]
10.31 **Glass Slipper** targets an ally character and returns it and the enemy on the directly opposite space (same location, same space index) to their owners' hands. No enemy across: only the ally returns. ASSUMED. [A55]
10.32 **El Charro Negro** On Reveal: your mana each round is +2 from now on, also +2 this round (spendable only in later rounds since planning is done); may exceed the normal cap of 10. On Death: −2 the same way, never below 0. Two copies stack. ASSUMED. [A56]
10.33 **Li'l Billy Goat Gruff** prevents any damage to it from an enemy unit that currently has Defender (combat and abilities). "Currently" is the source's effective traits at the damage event: a character resolving its own On Reveal does not yet have foreign auras such as Don Quixote's "Enemies here have Defender" (5.4 / A69). On Reveal adds a Billy Goat Gruff token to hand. ASSUMED. [A57]
10.34 **Billy Goat Gruff** is a 5-cost 6⚔️/2❤️ Neutral token; not deckable; vanishes when it dies or is discarded (no graveyard card); a return to hand puts it in hand (A71). Same prevent-Defender-damage static as Li'l Billy. On Reveal adds Big Billy Goat Gruff to hand. [A58]
10.35 **Queen Guinevere** gives each of your 3 barriers a Shield: the next damage instance to that barrier is fully absorbed and the shield is used up (same as unit Shield, A10). Does not stack beyond one per barrier. A destroyed-and-respawned barrier has no shield. ASSUMED. [A59]
10.36 **Prince Charming** uses the existing `removeAbilities` effect (Holy Water) on another target character (either side); mute is permanent (Steam v0.9.1) and follows the card through hand, deck, and graveyard. [A33]
10.37 **Tigger** after combat, if alive, returns to your hand; ❤️ buffs are kept like on any return to hand (6.8); damage is cleared; the hand card's ⚔️ becomes 2× the ⚔️ it left with (buffs included) via `hand_deltas`. Replaying it uses the doubled ⚔️. Counts as returned from play to a hand. [live client 2026-12-23] [A60]
10.38 **Little Miss Muffet** whenever an ally character of hers leaves play by being returned to your hand (not by dying), summons `itsy-bitsy-spider` on the space it left, if still free. A token returned to hand still triggers this, including when the hand is full and the token then vanishes. ASSUMED. [A61]
10.39 **Barry** when another character (either side) at Barry's location takes damage and survives, return it to its owner's hand after the damage step settles. ASSUMED. [A62]
10.40 **Butch Cassidy** when you play (from hand) another character at Butch's location, Butch returns to your hand. [live client 2026-12-23] [A63]
10.41 **Buffalo Bill** has Snipe 1. When you play (from hand) another character anywhere, 1 damage to the enemy barrier in that character's lane. ASSUMED. [A64]
10.42 **Pied Piper** picks a uniformly random character card from the opponent's deck, removes it, and summons it under your control on a random free space on your side at Pied Piper's location (summoned, not played: no On Reveal). Nothing if the deck has no character or there is no free space (the card stays in their deck; space is checked first so a failed summon does not reveal a pick). The summoned card is public. ASSUMED. [A65]
10.43 A card added to hand by a public effect (named `addToHand`, Glass Slipper / Billy Goat Gruff creates, returned cards) is known to the opponent in `State.known_hand`. Pied Piper's pick is public because it enters the board. ASSUMED. [A66]
10.44 **Phantom of the Opera** alignment Evil. [A67] [game data 0.9.1]
10.45 **Big Billy Goat Gruff** is a 7-cost 8⚔️/3❤️ Neutral token; not deckable; vanishes when it dies or is discarded (no graveyard card); a return to hand puts it in hand (A71). Same prevent-Defender-damage static as Li'l Billy. On Reveal destroys all enemies with Defender at its location, including Defender granted by a static (Don Quixote). Allies with Defender are not destroyed. [A68]
10.46 **Lady of the Lake** "When you play a Good character, give it Defender" does not grant Defender to herself when she is played. Other Good characters you play still get it. [A77] [game data 0.9.1]
10.47 **On Kill** (`event: kill` on a character, Huntsman) runs only if the killer is still alive (more than 0 Health) when the trigger would run after the damage exchange. Simultaneous both-die: no On Kill. No location uses this event. [A78] [game data 0.9.1]
10.48 **Trash for Treasure** draws 2 only if a character was actually destroyed. [A82] [game data 0.9.1]
10.49 **Dragon's Breath**: if the 1 damage kills the ally, there is no second hit. If it survives, it hits with its current Power (a "when damaged" buff counts). [A83] [game data 0.9.1]
10.50 **Boogeyman**: on equal lowest Power the one with the lowest Health dies; only if that is equal too, random. Other `lowest`/`highest` users (Quasimodo lowest cost, Captain Ahab highest cost, The Hill `allExceptHighest`) are unchanged. [A84] [game data 0.9.1]
10.51 **Esmeralda**: the random ally is chosen only among allies that do not already have Shield (printed or granted, and not used up); if all have it, nothing. [A85] [game data 0.9.1]

## Open questions

The engine code marks each assumption with its id (A1, A2, ...), so changing one is a local edit. A Tracker log or a Koin ruling settles them; ask Chris only if neither does.

| id | question | engine default |
|---|---|---|
| A1 | What is "the top character of your deck"? | random character in deck |
| A2 | Which space faces which? | space i faces space i |
| A3 | Simultaneous second barrier loss? | draw |
| A4 | Barrier heal cap | current max (20/40/10) |
| A5 | Mulligan return timing | after redraw (swapped cards cannot come back; owner 2026-12-20) [live client 2026-12-23] |
| A6 | Game Start order | priority player first |
| A7 | Start-of-round effects order | priority player first |
| A8 | Planned unit's space filled before it resolves | random empty space there, else back to hand (not `entersHand`; vanishes if the hand is full — A70) |
| A9 | When deaths are checked in combat | after each space's strikes (both sides' hits at one space land together) |
| A10 | Shield scope | whole of one damage event |
| A11 | Buff persistence | ⚔️ and ❤️ buffs persist through graveyard, hand, deck, and every return to hand (any source); Shield and Double Attack grants do not [C 2026-12-23] [live client 2026-12-23] |
| A12 | Simultaneous strikes; First Strike | simultaneous; First Strike first |
| A13 | Double Attack timing | second attack right after first; each attack fires attack triggers |
| A14 | Which Defender defends | Defender takes attacks that would otherwise hit the barrier at its location (nothing across); the leftmost non-stunned Defender first. An attack with a character across hits that character. A Defender that tanks an attack deals damage back to the attacker like a normal blocker. |
| A15 | Move: where to, and cost | once per game per character (owner ruling 2026-12-18); Dorothy: once per round; 0 mana, any empty own space; instant, before any card in the plan (owner ruling 2026-12-14) |
| A16 | Move effect onto an occupied space without "swap" | fails; move `as` bind is inserted only if the unit actually moved (owner 2026-12-14) |
| A17 | Trigger order | event card, then active player's L→R, then opponent's |
| A18 | Is there a draw in round 1? | yes: 4 opening cards, then 1 drawn in round 1 |
| A19 | How long does Stun last? | through the next combat; a Stun applied during combat after the unit's attack ends with that combat |
| A20 | Location "you" / `firstOnly` | per player for `played` + `side: any`; `filled` fires on any occupation that fills a side (play, summon, Move, effect move); both players on a same-check-point tie; otherwise once total. Already-full at location reveal fires then (before plan), both if both full [game data 0.9.1] (owner 2026-12-21, live client, Christmas Clash SF G1) |
| A21 | Does `damaged` fire if the damage kills the unit? | yes |
| A22 | `played` vs `entersPlay` vs `summoned` | `played` = from hand; `entersPlay` includes summons; `summoned` = effect put-into-play only |
| A23 | When does `beforeCombat` fire? | after both reveals, before combat, priority order |
| A24 | Is overdraw a discard? | no: the card evaporates; no on-discard triggers |
| A25 | What is `winningHere`? | original barrier ranks above a respawned one; same state, strictly more current HP; tie = nobody (owner ruling 2026-12-16) |
| A26 | Transform | printed stats/traits/abilities of the new card; no buffs, no damage; no On Reveal / `entersPlay`; in hand, replace the card |
| A27 | Copy (`copyOf`) | source's current power, max health and traits, undamaged; Cloning Lab / Reflecting Pool copies trigger their own On Reveal (live client 2026-12-22); Echo Cavern copies do not (live client 2026-12-23); other copies do not (ASSUMED); no player-chosen target/space for a copy (ASSUMED); summoned not played |
| A28 | How does `chance` roll? | the game's seeded RNG (`rng.chance`) |
| A29 | `cast` | no mana, not "played" (no `spellPlayed`) |
| A30 | Ruin a location | it loses all abilities for the rest of the game |
| A31 | `delayed.at: beforeCombat` | same round, after reveals, before combat |
| A32 | Stat / cost layering | printed → permanent buffs → static stats → end-of-round; `powerEqualsHealth` last (current Health); cost ≥ 0 |
| A33 | `removeAbilities` / `suppress` | strip triggered/static abilities and all keyword traits, printed or granted (owner ruling 2026-12-20); buffs and Stun stay |
| A34 | Location `thisRound` cost | only the round that location is revealed |
| A35 | `repeatAbilities` who | unit/emblem: controller's allies; location: both; repeats skip gates |
| A36 | `healBecomesDamage` | replace the heal amount with damage to that target |
| A37 | Cost `setTo` vs delta | deltas first, then `setTo` replaces |
| A38 | Face-down planned characters during reveal | occupy their spaces from the start of reveal (before planned Moves) and count for unfiltered `count`/`exists`/`filled`; cannot be targeted, damaged, buffed, or destroyed; cannot be moved except by Jabberwock's pull (live client 2026-12-23), which is not a `moved` event; no alignment/cost/name for filters (owner 2026-12-21: a Move can complete a fill while another unit there is still face-down) |
| A39 | Character target on an own space reserved by an earlier planned unit | refers to that unit once it enters; tracks by uid (A8); fizzles if the unit never enters or is gone |
| A40 | Temporary cards not played | discarded before combat with "discard before combat" cards; on-discard triggers fire (in-game tooltip; owner 2026-12-16) |
| A41 | Sandman spell cost floor | own spells with printed cost ≥ 1 cannot go below 1 while an unsilenced own Sandman is in play; printed 0 stays 0; opponent unaffected |
| A42 | Enchanted Forest random keyword | uniform among those of the 9 the character does not already have (printed, granted, or static); Snipe = Snipe 1; Move = `movable`; nothing if it has all 9 [game data 0.9.1] |
| A43 | Nottingham Battlements Snipe 2 | first play from hand per player; existing Snipe N becomes max(N, 2) |
| A44 | Phantom of the Opera survive-damage move | Wicked Witch move to the right, including 8.x edge-crossing |
| A45 | Phantom's Mask destination | uniform random free space on its own side, any location except current space (including other free spaces at the same location); no free space = nothing; counts as a move [live client 2026-12-23] |
| A46 | Gargoyle "enters play here" | played, summoned, or put from another zone, either side, not self; moving in from another location does not count; 1 damage from Gargoyle [game data 0.9.1] |
| A47 | Balor on enemy move | damage = Balor's current ⚔️ after the move; planning Moves count when they resolve |
| A48 | Blue Knight "losing here" | opponent `winningHere` (A25), including broken original = losing; permanent +2/+2 each beforeCombat; alignment Neutral [game data 0.9.1] |
| A49 | Moriarty "any card moved this round" | either side, anywhere, even if the mover later left; permanent buff that round |
| A50 | Sherlock On Reveal / enters hand | enemy planned a Unit here this round (start-of-reveal snapshot; need not still be on the board); own draws count for +1/+1; overdraw does not [game data 0.9.1] |
| A51 | Watson after combat | draw 1 if the opponent did not plan a Unit at its location this round (same snapshot as A50) [game data 0.9.1] |
| A52 | Jabberwock pull | enemies played this round including face-down planned ones, play order (A7), uniform random free space at its location, skip if already there (live client 2026-12-23) |
| A53 | Bass Reeves spell tax | opponent's spells +2 while in play, stacks, before the ≥0 floor [live client 2026-12-23] |
| A54 | Cinderella return counter | global both players, tokens included (even if they then vanish from a full hand), counted before she is played; static +1/+1 per |
| A55 | Glass Slipper | chosen ally and the enemy on the opposite space; no enemy = ally only |
| A56 | El Charro Negro mana | +2 each round from now on, also +2 this round, may exceed cap 10; On Death −2, never below 0; stacks |
| A57 | Li'l Billy Goat Gruff | prevent damage from an enemy unit that currently has Defender |
| A58 | Billy Goat Gruff token | 5-cost 6/2 Neutral, prevent Defender damage, On Reveal adds Big Billy, not deckable, vanishes on death/discard (no GY); return to hand goes to hand (A71) |
| A59 | Queen Guinevere barrier Shield | next damage instance fully absorbed, one per barrier, gone after respawn |
| A60 | Tigger bounce | return after combat if alive; hand ⚔️ = 2× ⚔️ as it left; ❤️ buffs kept like any return (6.8); damage cleared [live client 2026-12-23] |
| A61 | Little Miss Muffet | ally returned to hand (not death) → summon itsy-bitsy-spider on the vacated space if free |
| A62 | Barry | other character at its location survives damage → return to owner's hand |
| A63 | Butch Cassidy | you play another character here → return Butch to hand [live client 2026-12-23] |
| A64 | Buffalo Bill | Snipe 1; you play an ally anywhere → 1 to the enemy barrier in that lane |
| A65 | Pied Piper | uniform random opponent-deck character, summoned (no On Reveal) on a random free space here on your side; check space first |
| A66 | Public hand/deck knowledge | named add-to-hand and returns are `known_hand`; Pied Piper's pick is public on the board |
| A67 | Phantom of the Opera alignment | Evil [game data 0.9.1] |
| A68 | Big Billy Goat Gruff token | 7-cost 8/3 Neutral, prevent Defender damage, On Reveal destroy enemies with Defender here (effective traits) |
| A69 | On Reveal vs foreign auras | while a character's own On Reveal resolves, other sources' statics (auras, location statics, emblems) do not apply to it; own printed traits and own statics do; they apply as soon as On Reveal finishes (owner 2026-12-21) |
| A70 | Planned cards leave the hand at reveal start | accepted Unit/Spell plays of both players leave the hand before the first `filled` check / planned Moves; they do not count toward the hand limit and cannot be discarded or selected as hand cards; a fizzle returns the card to the end of the hand with no `entersHand`; a full hand vanishes it; mid-reveal game end returns unresolved cards (ASSUMED, follows from A38); cards already played this round cannot be discarded by Genie or Captain Ahab (owner 2026-12-23) |
| A71 | Token returned from play to a hand | goes to its owner's hand like any other character (stat deltas, muted, known_hand, bind, entersHand, hand limit); replayable for printed cost. Dying/discarded tokens still leave no graveyard card. Full hand = vanishes, no discard triggers. Owner report 2026-12-22 on Ballroom; no official text found |
| A72 | Hand order | new cards enter on the left; "rightmost" is the oldest card still in hand (live client 2026-12-23). Storage keeps index 0 = oldest. |
| A73 | Planned card price is fixed at planning | each accepted Unit/Spell is priced once at set-aside with the same prices `plan::validate` used (own planned Moves applied, earlier card plays of the same plan not on the board) and that mana is deducted then; reveal does not re-price or check affordability; A8 no-space still refunds; mid-reveal game end returns unresolved cards without refunding their prepaid mana [live client 2026-12-23] |
| A74 | Destroyed cost dies before the rest of the list | when `destroy` is not last in its effect list and a target is actually destroyed, settle that death (On Death + repeats, location death triggers, Rebirth, graveyard) before the next effect; later effects keep the destroyed card and original location from that moment (not a Rebirth replacement); last-in-list `destroy` and a miss keep today's order; Merlin / prophecy / Mirror repeats each run the same path; combat and damage deaths unchanged [live client 2026-12-23] |
| A75 | Discarded token's printed cost | an effect that uses a discarded card's cost (Captain Ahab) still uses that printed cost when the card is a token that vanishes and leaves no graveyard card |
| A76 | Location draw weights | pick rarity by weight among rarities still left in the pool (common 530, rare 400, very rare 60, ultra rare 10), then uniform within that rarity, no repeats; unknown rarity = common; default pool omits `inRankedPool: false` [game data 0.9.1] |
| A77 | Lady of the Lake | does not grant Defender to herself when she is played; other Good characters you play still get it [game data 0.9.1] |
| A78 | On Kill | fires only if the killer has more than 0 Health after the damage exchange; simultaneous both-die = no On Kill. No location uses `event: kill` [game data 0.9.1] |
| A79 | Repeated On Reveal chosen target | the repeat restores the original target list; legality is re-checked (dead / left / filter miss = nothing). Spell repeats already clone play targets [game data 0.9.1] |
| A80 | Random empty space | one uniform draw over all empty (location, space) pairs of allowed locations; several summons redraw; `here`/`each` unchanged. Move `anotherLocation` already uniform over other locations' empty spaces [game data 0.9.1] |
| A81 | Trample × damage multiplier | overflow is not multiplied a second time; unblocked barrier hits still doubled once [game data 0.9.1] |
| A82 | Trash for Treasure | draws 2 only if a character was actually destroyed [game data 0.9.1] |
| A83 | Dragon's Breath | if 1 damage kills the ally, no second hit; if it survives, hit with current Power [game data 0.9.1] |
| A84 | Boogeyman lowest | equal lowest Power → lowest remaining Health, then random. Quasimodo / Ahab / The Hill unchanged [game data 0.9.1] |
| A85 | Esmeralda Shield | random among allies that lack Shield (effective, not used up); all have it → nothing [game data 0.9.1] |
