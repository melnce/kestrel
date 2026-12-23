# Owner rulings

Chris's answers, verbatim where short. Newest last. A ruling supersedes printed text and fan sources (see rulebook adjudication order).

## 2026-12-13 (comments on the research doc)

- **Barrier respawn.** "if you destroy a barrier it respawns at 40hp unless there is a location effect stating otherwise (return at 10hp e.g.). you either destroy 2 ordinary 20hp barriers in different lanes or 1 20hp and then the 40hp barrier that spawns after in the same lane"
- **Overflow and respawn timing.** "no excess damage does not carry over. but it resets mid combat. so if the barrier has 3 hp and robin hood snipes it for 3 it will die and respawn as 40hp barrier and robin hood will hit it for 4 attack. but lets say a 10/10 will hit it it will go down to 0 and respawn as 40"
- **Snipe unblocked.** "yes snipe plus power"
- **Blocking.** "you can block a 10/10 with a 1/1 unless it has trample ... or if it has snipe like robin hood. he will deal 3 snipe damage to the barrier even when blocked"
- **Mana Battery.** Applies wherever it is on the board: unspent mana carries over. Only once it is revealed: "unrevealed locations have no effect".
- **Fatigue.** "1 to all barriers then 2, 3, 4, 5 etc."
- **Reveal order within a player.** "play order"
- **Round-1 priority.** Random; no compensation for the other player; no known card or location changes priority.
- **Randomness.** Uniform among legal options; a random spawn with one space left is forced. Locations spawn by rarity.
- **Rounds and timer.** No round cap. A timer exists; it should not limit the bot for now.
- **Draw and hand.** 1 card per round. Hand limit 10. A card drawn into a full hand "gets evaporated", not discarded: on-discard effects do not fire.
- **Conveyor Belt and Magic Carpet (Chris, 2026-12-13):** a character moving one space right (left) from the last (first) space of a location moves onto the first (last) space of the next (previous) location if it is free.
- **Defender (Chris, 2026-12-13, revised after playtest):** a Defender only tanks attacks that would hit the barrier, from any space at its location; leftmost first. An attack with a character across stays with that character.
- **Targets follow the character (Chris, 2026-12-13):** a targeted spell still hits its target if the target moved before the spell resolved.
- **Defender strikes back (Chris, 2026-12-13):** a Defender that tanks an attack deals damage back to the attacker like a normal blocker.
- **Face-down cards (Chris, 2026-12-13):** planned characters sit face-down on their spaces during reveal; they count for 'cards here' but cannot be affected until they reveal.

## 2026-12-14 (planning Moves)

- **Moves are instant (Chris, 2026-12-14):** "moving is instant. there is a rule you need to move before placing any cards otherwise it doesnt work anymore. but moving is instant. so i can move a unit and place/move another one to that field." A planned Move relocates the unit immediately for later plays in the same plan (vacated space is free; destination is taken). At reveal, both players' planned Moves resolve first (priority player, then the other), before face-down marks and before any card. The opponent does not see those Moves until reveal.
- **En Passant damage only if the move happened (Chris, 2026-12-14):** "en passant forces you to move an ally first and fore most. and you cant move to occupied spaces. so either you move to a free space or you cant play en passant im pretty sure. then it does damage after it moved to a place to the opposite unit should there be one there". If at resolution the move cannot happen (destination no longer free, or the ally gone/face-down), the spell does nothing further: no damage. Engine: a `move` op inserts its `as` binding only when the unit actually moved; a later effect selecting `{"pick":"bound"}` then finds nothing. The "can't move to occupied spaces" / "planning only offers free spaces" part is superseded by 2026-12-17: you may plan En Passant onto an occupied field; it fizzles unless that field is free when it resolves.

## 2026-12-16 (Temporary discard)

- **Temporary cards are discarded before combat (Chris, 2026-12-16):** follow the in-game tooltip: "This will be discarded before combat if it is not played." An unplayed Temporary card is discarded after both reveals and before combat, together with Impundulu / Sultan's Court / King Shahryar "discard before combat" cards, so on-discard triggers fire. It is not silently removed at end of round.

## 2026-12-16 (`winningHere` / Treasure Cave)

- **`winningHere` is the healthier barrier (Chris, 2026-12-16):** true for the player whose barrier in that lane has strictly more current HP than the opponent's. Equal HP means nobody is winning. Characters and Power play no part. Use the stored `hp` value (no special case for respawned barriers). Overrides the previous A25 assumption (strictly greater combined Power of characters here).

## 2026-12-16 (winning/losing here: broken original barrier = losing)

- **winning/losing here: broken original barrier = losing (Chris, 2026-12-16):** a player whose original barrier in that lane was already broken (`respawned == true`) is behind a player who still has the original barrier (`respawned == false`), whatever the HP numbers say (40/40 respawned vs 3/20 original: the respawned side is losing). Only when both sides are in the same state (both original or both respawned) does strictly higher current `hp` win. Same state and equal HP = nobody is winning or losing. `losingHere` is the exact mirror of the opponent's `winningHere`. Overrides the earlier 2026-12-16 reading that used stored `hp` with no special case for respawned barriers.

## 2026-12-17 (En Passant onto occupied)

- **En Passant may target an occupied own space (Chris, 2026-12-14 and 2026-12-17):** "you can play en passant on a field that is not free. en passant will just fizzle if the character on the targeted field is not removed or moved or killled first". Planning offers every own space (empty, occupied, or holding an own planned unit). At resolution the move only happens if the destination is free; damage only happens if the move happened (same engine binding as 2026-12-14). Supersedes the 2026-12-14 note that planning only offers free spaces.

## 2026-12-18 (Move once per unit)

- **Keyword Move is once per game per character (Chris, 2026-12-18):** "remove the top right boot icon when the unit moved. (is like that in game since you can only move once)" and "i think i saw roo move twice just now so only one move should be possible". A unit with Move may use the keyword Move once while it stays in play; the in-game card loses its top-right boot icon after that Move. Effect moves (Twister Toss, Magic Carpet, Conveyor Belt, En Passant, swaps, …) do not spend the keyword. Dorothy is the exception: "I can Move each round."

## 2026-12-21 (On Reveal before foreign auras)

- **A character's own On Reveal resolves before other sources' auras apply to it (Chris, after tournament replay):** "Robin Hood's On Reveal effect triggers before Don Quixote gives him Defender." While a character's own On Reveal abilities resolve, static modifiers from other sources (other units' auras such as Don Quixote's "Enemies here have Defender", location statics, emblems) do not yet apply to that character. They apply as soon as its On Reveal has finished. Its own printed traits and its own statics apply as usual. Location trigger suppression ("On Reveal abilities don't trigger here") is not a static on the unit and still applies.

## 2026-12-21 (Fill any way; Christmas Clash SF G1)

- **"First player to fill this location" (Chris, from the live client):** a side fills a location when all its own spaces there are occupied, however that happened: a play, a summon/token (including Legion-style "fill your board", Cloning Lab copies, rebirth), a planned Move during reveal, or any effect that moves a character there (Flying Monkey, Jabberwock, Wicked Witch, edge moves into the next location, etc.). It only matters whether the side is filled, not how. Face-down planned characters count toward filled (A38). If both players fill at the same time, both get the effect (Overloaded Circuit deals 5 to both barriers there; Knowledge Vault: both draw). Otherwise only the first player to fill gets it, once per game. Applies to every location with this mechanic (`event: filled`, `firstOnly: true`), not per id. Observed live: Overloaded Circuit fired when a planned Move completed the fill, with that player's other unit still face-down there.

## 2026-12-22 (Ballroom / token return to hand)

- **Tokens returned to hand (Chris, 2026-12-22):** on Ballroom ("After combat, return a random character here to it's owner's hand for both players."): "didnt put it into our hands. it destroyed them". A token character returned from play to a hand goes to its owner's hand like any other character. Dying or discarded tokens still leave no graveyard card. No official text found. [A71]

## 2026-12-23 (buffs on return to hand)

- **Every card keeps its ⚔️ and ❤️ buffs when it returns to hand (Chris, 2026-12-23):** whatever returns it (Stroke of Midnight, Glass Slipper, White Queen, Barry, Butch Cassidy, Midnight Belltower, Tigger, a graveyard return such as Dracula, …). Shield and Double Attack grants still do not persist. [A11] [A60]

## 2026-12-23 (Genie / Captain Ahab vs already-played cards)

- **Cards already played this round cannot be discarded by Genie or Captain Ahab (Chris, 2026-12-23):** a unit or spell that has already been played this round is not a legal discard for Genie or Captain Ahab. Matches A70: planned cards leave the hand at the start of reveal and cannot be discarded.

## 2026-12-23 (planned card price is fixed)

- **Costs are paid at planning and fixed there (live client 0.9.1, 2026-12-23):** round 3, both players 4 mana; the priority player reveals Bass Reeves ("Your opponent's spells cost 2 more to play"); the opponent's earlier planned Toto (1), Defense Matrix (0), and En Passant (3) all resolve at exactly those prices. Mana is spent during planning; nothing that happens during the reveal changes the price of a planned card. [A73]

## 2026-12-23 (destroyed cost dies before the rest of the effect)

- **A destroyed cost dies before later effects of the same list (live client 0.9.1, 2026-12-23):** Off With Your Head! on Mary: Mary leaves, her On Death resolves, Queen of Hearts repeats it, then the copies appear. On Frank's Monster: it is destroyed, Rebirth brings it back, then the copies appear (base stats, not the reborn unit). Trash for Treasure on Golden Egg: the Golden Goose arrives, then the two cards are drawn; same with Three Blind Mice. [A74]
