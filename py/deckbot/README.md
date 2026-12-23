# deckbot

Find strong 1-Legendary + 12-card lists by playing them against a field of
community lists with a fast bot, fitting a Bayesian logistic model, and
searching locally for better lists. After a balance patch:

```text
# from the repo root, with py/ on PYTHONPATH (or: cd py)
cargo build --release --bin deckduel

python -m deckbot auto --run DIR --lists closed-decks.json --cards cards.json \
    --spec greedy --rounds 5 --games 400 --threads 8
python -m deckbot final --run DIR --lists closed-decks.json --cards cards.json \
    --spec greedy --games 200 --threads 8 --per-legendary 1
python -m deckbot report --run DIR --lists closed-decks.json --cards cards.json
```

On Windows the same commands work; use `--threads` around your core count and
`--duel target\release\deckduel.exe` if the binary is not on `PATH`.

`--lists` is the `closed-decks.json` shape: `cards` (id array) and `lists`
(Legendary → rows `[weight, 12 indexes]`). `--cards` is a JSON list (or
`{"cards": [...]}`) of objects with `id`, `type`, `cost`, `alignment`,
`legendary`. `--results` is optional tournament records (player, event,
game wins/losses, two decks). None of those files belong in this repo.

`--field-events Event=weight,...` (on `round` / `auto` / `final` / `report`)
is the weight per deck for that event in the opponent mix. Default: every
event in the records counts 1. `Q3=1,Main=2` is the old Q3/Main mix. An
event named there that is not in the records is an error. Human-correction
intercepts use every event found in the records.

`final` chooses candidates with half of the human correction (`HALF_CORR`).
`--per-legendary N` (default 1) keeps that many new decks per Legendary, at
least 3 cards apart, plus the best real list. `--decks FILE` adds extra
`tag deck` lines. If `pairs.json` exists, the best pair from it is included.

`--spec` is a kestrel policy (`greedy`, `matrix`, `matrix-net:PATH@…`).
`--deck-info` is `open` (default) or `closed`. `play` / `auto` / `final` call
`deckduel`, which appends `id scoreA rounds` per game and resumes by skipping
ids already in `--out`.

Other commands: `init` (round-1 mix of real and mutated lists), `round` (fit
and write the next schedule), `play` (newest schedule), `pairs` (two decks
with no shared card). `pairs` starts from disjoint pairs people brought when
`--results` is set, otherwise a seeded random sample of disjoint real lists;
`--starts N` (default 300, 0 = all) caps how many of those it optimises, and
it prints progress. Ranking uses half of the human correction (`HALF_CORR`). Kill `auto` at any point and rerun the same command.

Requires numpy and scipy (`pip install -r py/requirements.txt` plus scipy).
No torch.

## Model

A deck’s logit is a sum of: a Legendary intercept, a main effect per card, a
Legendary×card term, a pair term for every unordered pair of the 12 cards,
nine count tables (cards costing ≤1, ≤2, ≤3, ≤4, ≥6, ≥7, spells, Good, Evil)
each with a learned value for 0…12, a table for *distance to the nearest real
list of that Legendary*, and linear + quadratic total cost (centred at 44,
scale 8).

Games are Bernoulli-ish observations of `score(A) − score(B)` with labels
1 / 0 / 0.5. The MAP is IRLS with a Gaussian prior; prior variances are
named constants in `model.py` (`VAR_LEGENDARY=0.1`, `VAR_CARD=0.015`,
`VAR_LEG_CARD=0.002`, `VAR_PAIR=0.0005`, `VAR_COUNT=0.02`, `VAR_NOVELTY=0.1`,
`VAR_COST=0.1`). Local search (`climb`) does improving single-card swaps
under spell counts 2–5 and an optional ban list. Odd posterior draws add a
ridge correction fit on human records (`hcorr`).

The nearest-list term is load-bearing: without it the search proposed piles
of expensive good cards that were predicted at 74% and really scored 51%.

Card ratings are not the bare card coefficient. On the half-corrected
coefficients, for each of the 6 best optimised decks of the 4 strongest
Legendaries the score is
`card + legendary×card + (pair sum with the deck) × 11 / (12 − card is in the deck)`.
The reported number is that mean minus the list-count-weighted mean over
cards, times 25 (percentage points near a 50% win rate). The report prints
every card and how many lists it is in.

## Limits

- The score has no matchup term: it is the strength against the average of
  the field.
- The rating of the top proposal is always too optimistic; only `final` with
  fresh seeds counts.
- The human correction comes from few records and is shrunk hard.
