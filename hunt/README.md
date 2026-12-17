# Gen 7 datagen hang: game 6720

- Engine: 791c8e8. Datagen seed 207, game index 6720 (--only-game 6720 --threads 1). The exact command is in hang_game.txt (paths are this PC's).
- Hunt: games 6000-6719 all finish (2.6-10.6 s each). Game 6720 runs for more than 300 s.
- Decks: p0 Robin Hood (with gargoyle, barry, en-passant, ...), p1 Dr. Frank (with little-miss-muffet, ...). The full lists are at the top of game6720_kdbg_tail.txt.
- The debug build (instrument.py, local only) aborted with over 2M effect applications in a single resolve_round (round 7). 4.39M debug lines in total. The tail file holds the last 300 entries.

The loop, all in round 7 and inside one resolve_round:
  TRIGGER little-miss-muffet (p1) -> Summon itsy-bitsy-spider at the "previous" space
  -> TRIGGER gargoyle (p0) -> Damage 1 to the event subject (the new spider)
  -> TRIGGER barry (p0) -> ReturnToHand the event subject
  -> little-miss-muffet triggers again -> ...
Trigger depth reaches 65. Each depth value appears 12-24 times in the window, so the chain branches (several listeners per step) instead of running as a single line. That makes it exponential and effectively endless, even if depth is capped.
