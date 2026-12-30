# B3: self-play value net

The matrix bot’s one-round lookahead scores each leaf with a hand-written logistic (`bot::eval`). This pipeline replaces that leaf with `P(me wins)` from a small net: **Rust generates games, PyTorch trains, Rust infers**. Terminal positions (`outcome`, or `destroyed >= BARRIERS_TO_LOSE`) stay exact.

## Encoding (`engine/src/bot/encode.rs`)

Layout version **3** (v1 and v2 nets still load and play). Perspective-masked: only what `me` can see at `Phase::Plan`. Terminal positions are not used as net inputs in the bot (they are scored exactly). A net is always fed the layout it was trained on.

**v2→v3 is a lossless fine-tune.** `train_value.py --init` of a v2 net on v3 shards inserts zero-initialised input columns into the first layer at the new own-hand power/health-delta indices and the whole opponent-hand block (id embeddings + present/delta dense); every other weight is copied, so the migrated net matches the v2 net on any state. **Retrain from scratch when switching from v1** (`--init` of a v1 net into v2 or v3 is refused). A net refuses shards from a different layout (mixed shard dirs are refused). `--residual --init` of a non-residual net is still refused.

Default datagen / `loop.py` layout stays **2** so a running v2 training queue is not surprised. Pass `--layout 3` to emit v3 shards; `loop.py --layout 3` will migrate a v2 `gen{K-1}` checkpoint. The first v3 generation should use `--window 1` (or only v3 shard dirs) until the window is all v3.

| const | value |
|---|---|
| `DENSE_LEN` / `DENSE_LEN_V2` / `DENSE_LEN_V1` | **510** / 460 / 406 |
| `IDS_LEN` / `IDS_LEN_V2` | **153** / 143 |
| `N_BOARD` / `N_LOC` / `N_HAND` / `N_DECK` / `N_GY` / `N_LEG` | 18 / 3 / 10 / 30 / 40 / 2 |
| `SLOT_DENSE` / `LOC_DENSE` / `HAND_DENSE` / `OPP_HAND_DENSE` / `GLOBAL_DENSE` | 18 / 8 / **6** (v1/v2: 4) / **3** (v3 only) / **72** (v1: 18) |
| `SYNERGY_DENSE` | **54** |

**Ids** (u16 vocab indices, 0 = empty). v1/v2 omit the opponent-hand block (deck starts at 31; `IDS_LEN_V2` = 143):

- `[0, 18)` board units, me then opponent, location-major then space
- `[18, 21)` location ids (revealed string id, or token `2` = unrevealed)
- `[21, 31)` own hand (table order, padded)
- `[31, 41)` opponent hand (v3; table order with holes). Known public cards get their vocab id; unknown slots stay 0
- `[41, 71)` own remaining deck, **sorted by vocab index** (multiset; order is not information)
- `[71, 111)` own graveyard, sorted
- `[111, 151)` opponent graveyard, sorted
- `[151, 153)` legendaries, me then opponent

**Dense** (f32, roughly `[0, 1]` or a small multiple):

- Board, 18 slots × 18: present, power/10, remaining/10, damage/10, doomed, muted, stun, defender, trample, first_strike, double_attack, deathtouch, shield, rebirth, movable, snipe/5, moved_this_round, temporary. Power / remaining / traits are **effective** (`game::unit_power`, `unit_remaining`, `unit_traits`).
- Locations, 3 × 8: revealed, ruined, my barrier hp/max/respawned, opp hp/max/respawned (hp scaled by 40).
- Own hand, 10 × 6 (v3; v1/v2: 4): present, effective cost/10, cost_delta/5, temporary, then **power_delta/10** and **health_delta/10** from `st.hand_deltas` for that hand uid (0 when absent). Same `/10` divisor as board power/remaining. v2 ignores `hand_deltas` and stays 4-wide.
- Opponent hand, 10 × 3 (v3 only): **present**, **power_delta/10**, **health_delta/10**. Filled only for cards in `known_hand(st, me, opp)` (public tracker plus nonzero `hand_deltas`). Unknown slots are all zero — including present. Temporary and `cost_delta` alone are not knowledge. Opponent hand **count** stays a global, as in v1/v2.
- Globals, first 18 as in v1, **me then opponent**: round/20, priority==me, mana/10, max_mana/10, bonus_next_round/5, hand sizes/10, deck sizes/25, fatigue/10, destroyed/2, emblem counts/4.
- Layout v2 appends **synergy counts** (54): own board units by alignment (3, /9) and with death/reveal/moved/damaged/barrierDamaged triggers (5, /9); opponent board the same (public); own hand discard/destroy/move enablers (3, /10) and every trigger event including spell/game-start (30, /10); own remaining deck by alignment (3, /25) and kind unit/spell (2, /25). Own side may use own hand/deck; unknown opponent hand/deck contents are not used.

**Not encoded (layouts 1–3):** unknown opponent-hand identities, opponent deck contents/order, unrevealed location ids, `st.rng`. Opponent hand **size** and deck **size** are globals. Two states that differ only in the identity of an unknown opponent hand card encode identically.

**Layout 4 (full view).** Same as layout 3 plus the opponent's private side, for a state where that side is known (sampled worlds, never the real hidden state at search time). Opponent hand is 10 slots × 6 dense fields (the same χ fields as own hand). Opponent remaining deck is a new sorted id block of 30 with its own bag (`emb_opp_deck`). Opponent private synergy (hand enablers/triggers, remaining deck by alignment and kind) is appended to globals (110 dense). `DENSE_LEN_V4` = **578**, `IDS_LEN_V4` = **183**, 5 bags. The layout-4 row of `me` is a pure function of the two layout-3 rows of `me` and of the opponent (`join_layout4`). Shards stay layout 3; `train_value.py --full-view` joins per batch via a partner index (no materialised copy). `--arch set` only; χ encodes both hands (no ω); `--init` from another layout is refused. `net.json` has `layout_version: 4`. A layout-4 net may only evaluate determinized worlds.

Sandbox live net: **sibD_dist** (`2ca5d7b` / `nets/sibD_dist.json`), compact-copied to `wasm/nets/strongest.json` (3,413,436 bytes). Residual set, layout 4, `residual_base: eval_v1`, 282,641 params, `emb` 8, hidden `[256,128]`. Live-setting match: sibD_dist with `worlds=64,top2w=64,oppm=100` against the previous live bot (sibD_big_rank + sibD_big_rank50, `worlds=24,top2w=24`), both with the other live options, closed lists, `decks/meta`, first 2,450 of 2,900 planned games: **1,342–1,107** with 1 draw, 1,225 pairs, pair score **0.5480** [0.5312, 0.5647], **+33.4 Elo** [+21.7, +45.2], about the same time per move (native **0.96×**, browser **0.94×** at 4 helpers). The last 450 games cannot change the verdict. The match ran on the card data before 0.9.1 (commit `4cce92b`). Previous live net: ensemble of **sibD_big_rank** (`ae1e916` / `nets/sibD_big_rank.json`) and **sibD_big_rank50** (`228eda5` / `nets/sibD_big_rank50.json`), compact 6,793,888 bytes, 282,641 params each, `sigmoid(mean of member logits)`. vs previous live sibD_big (`worlds=8,top2w=8`), both with the other live options, closed lists, `decks/meta`, 2,900 games: **1,514–1,386** with 0 draws, 1,450 pairs, pair score **0.5221** [0.5062, 0.5379], **+15.3 Elo** [+4.3, +26.4], about **2.2×** native / about **2.3×** in the browser. The pair alone vs sibD_big at `worlds=4,cands=24,anchors=12`, open lists, 8,000 games: **4,090–3,905** with 5 draws, **+8.0 Elo** [+1.7, +14.4]. Previous **sibD_big** (`009724f` / `nets/sibD_big.json`, blob `dfacd3ba37ff8cddf4186d49dca03cbdb3a384bd`): at `top2=5,top2w=3`, closed lists: **4,186–4,010** with 4 draws over 8,200 games, pair score **0.5107** [0.5013, 0.5202], **+7.5 Elo** [+0.9, +14.0], ~1.06× time/move natively. Previous **sibA** (`7a2259b` / `nets/sibA.json`, blob `7458fe35ec1ed8b123e5d3d1b3d9e68ac5132479`): vs gen13d **1,083–915** / 2,000 games, **+29 Elo**. Live setting: **1,077–921** with 2 draws over 2,000 games, **+27.2 Elo** [+14.3, +40.1].

**Ensembles.** Inline `{"ensemble": [member, …]}` (no nested ensembles). `python py/make_ensemble.py a.json b.json -o out.json` writes compact JSON: no indentation, every weight the shortest decimal that parses back to the same f32 (`py/compact_json.py`). `--pretty` is indent=2 with 17-digit floats (the two source files together were ~12.3 MB; pretty ensemble 21,370,955 bytes; compact 6,793,888). Rust load of pretty vs compact: 567,158 numbers and 1,000 positions × 2 seats, all f32 bits identical.

**Vocabulary:** `""` (0), `"<unknown>"` (1), `"<unrevealed>"` (2), then every card and location **string** id in the db, sorted. A string the net has not seen maps to 1. Stored in each shard and in `net.json`.

**Seat-swap symmetry:** skipped. `State` has many player-indexed fields; a faithful swap is not a one-liner. Perspective-masking tests cover hidden opponent cards, rng, and unrevealed location ids.

## Static features (`engine/src/bot/features.rs`)

`card_features(db, card)` / `location_features(db, loc)` are derived only from card/location data (never hand-written per id). Names are stable; loading a net maps `W_f` **by name** (a feature missing in the current build contributes 0; extra current features are ignored).

**Cards** (`F_card` = structured + text tokens):

- kind (unit/spell), legendary, token, uncastable, cost/10, printed power/health /10, alignment one-hot
- every printed trait (stun, defender, trample, snipe/5, shield, rebirth, first strike, double attack, deathtouch, movable, temporary)
- every ability (incl. spell body and game-start body): trigger multi-hot (`trig_reveal`, `trig_death`, `trig_discard`, `trig_damaged`, `trig_survived_damage`, `trig_moved`, `trig_attack`, `trig_barrier_damaged`, `trig_damages_barrier`, `trig_enters_play`, `trig_enters_hand`, `trig_filled`, `trig_round_start`, `trig_after_combat`, `trig_spell`, `trig_game_start`, … plus schema events the engine still parses as unknown), `abil_cond` / `abil_once_per_round` / `abil_first_only`, condition multi-hot
- op multi-hot (damage, heal, buff, destroy, summon, draw, discard, move, return, stun, grant trait, emblem, transform, …) with summed constant amounts; count/stat/counter/event amount flags; target side (self/ally/enemy/any/owner) and scope (here/all/adjacent/random/chosen/everywhere); alignment filters in selectors
- statics/modifiers (cost, heal→damage, redirect, damage multiplier, respawn health, keep mana, …)
- **text**: bag of lowercase `[a-z0-9]+` tokens from printed text (and ability `printed`), over the vocabulary of words appearing in ≥2 cards/locations (multi-hot, `text_<word>`)

**Locations** (`F_loc`): the same ability/static/op/trigger block plus text tokens (no kind/cost/stats).

On the current `cards/sets` db: **`F_card` = 308**, **`F_loc` = 286** (161 text tokens that appear in ≥2 cards/locations). Structured names (`features.rs`):

Card-only: `kind_unit`, `kind_spell`, `legendary`, `token`, `uncastable`, `cost`, `power`, `health`, `align_good`, `align_evil`, `align_neutral`, `trait_first_strike`, `trait_double_attack`, `trait_trample`, `trait_deathtouch`, `trait_defender`, `trait_shield`, `trait_rebirth`, `trait_movable`, `trait_stun`, `trait_temporary`, `trait_snipe`.

Shared (cards and locations): `trig_reveal`, `trig_cast`, `trig_death`, `trig_discarded`, `trig_survived_damage`, `trig_damaged`, `trig_kill`, `trig_attack`, `trig_damages_barrier`, `trig_before_combat`, `trig_after_combat`, `trig_round_start`, `trig_enter_from_graveyard`, `trig_moved`, `trig_death_or_discarded`, `trig_would_be_drawn`, `trig_played`, `trig_spell_played`, `trig_discard`, `trig_enters_hand`, `trig_enters_play`, `trig_barrier_damaged`, `trig_healed`, `trig_ally_ability`, `trig_first_discard_each_round`, `trig_filled`, `trig_at_round`, `trig_unknown`, `trig_spell`, `trig_game_start`; `abil_cond`, `abil_once_per_round`, `abil_first_only`; `cond_on_middle_space`, `cond_target_survived`, `cond_exists`, `cond_winning_here`, `cond_enemy_played_here`, `cond_bound_matches`, `cond_not_in_hand`, `cond_in_hand`, `cond_unknown`; `op_damage`, `op_damage_amt`, `op_heal`, `op_heal_amt`, `op_heal_all`, `op_buff`, `op_buff_power`, `op_buff_health`, `op_buff_multiply_power`, `op_destroy`, `op_summon`, `op_summon_count`, `op_add_to_hand`, `op_draw`, `op_draw_count`, `op_discard`, `op_move`, `op_return`, `op_mana`, `op_mana_amt`, `op_grant`, `op_stun`, `op_emblem`, `op_transform`, `op_choose`, `op_if`, `op_delayed`, `op_chance`, `op_destroy_deck`, `op_ruin_location`, `op_remove_abilities`, `op_repeat`, `op_shuffle`, `op_cast`, `op_unknown`; `grant_*` for each trait; `tgt_self`, `tgt_ally`, `tgt_enemy`, `tgt_any`, `tgt_owner`, `tgt_here`, `tgt_all`, `tgt_adjacent`, `tgt_random`, `tgt_chosen`, `tgt_everywhere`, `tgt_other_locations`; `amt_count`, `amt_stat`, `amt_counter`, `amt_event`; `filter_align_good`, `filter_align_evil`, `filter_align_neutral`; `mod_redirect`, `mod_keep_mana`, `mod_barrier_respawn`, `mod_barrier_respawn_hp`, `mod_damage_mult`, `mod_damage_mult_factor`, `mod_cost`, `mod_cost_delta`, `mod_cost_set`, `mod_traits`, `mod_stats`, `mod_suppress`, `mod_repeat_abilities`, `mod_heal_becomes_damage`, `mod_remove_abilities`, `mod_across_has_traits`, `mod_repeat_first_spell`, `mod_unknown`. Then `text_<word>` for each vocab token.

Top 30 card features by how many cards are nonzero: `cost`, `health`, `kind_unit`, `power`, `align_neutral`, `text_on`, `text_to`, `text_a`, `tgt_ally`, `align_good`, `tgt_everywhere`, `align_evil`, `text_damage`, `text_your`, `kind_spell`, `text_reveal`, `trig_spell`, `text_1`, `text_when`, `text_i`, `trig_reveal`, `tgt_chosen`, `text_hand`, `tgt_all`, `tgt_self`, `op_buff`, `op_damage`, `text_character`, `text_deal`, `text_here`.

## Architecture

Shared embedding dim `E` (default 16). **Separate embedding tables** for board, location, hand, own-deck bag, own-gy bag, opp-gy bag, legendaries bag.

**v2:** every id slot/bag is `emb(id) + W_f · feat(id)` (one `W_f` for cards, one for locations; same `E`). Empty id 0 has zero features. Training uses **id dropout** (`--id-dropout`, default **0.2**): replace the slot id by `<unknown>` but still add `W_f · feat(original id)` so the net cannot rely on memorizing ids.

Concatenated vector `x` (length `in_dim(E) = 45E + 510`, so **1230** at `E=16`; v2 was `35E + 460` = 1020; v1 was `35E + 406` = 966):

1. For each of 18 board slots: `emb_board[id] ∥ slot_dense` (E+18)
2. For each of 3 locations: `emb_loc[id] ∥ loc_dense` (E+8)
3. For each of 10 own-hand slots: `emb_hand[id] ∥ hand_dense` (E+6; v1/v2: E+4)
4. For each of 10 opponent-hand slots (v3): `emb_hand[id] ∥ opp_hand_dense` (E+3). Unknown slots are id 0 and dense 0
5. Four bags of dim E: sum of embeddings with **id 0 skipped** (own deck, own gy, opp gy, legendaries)
6. Global dense (72; v1: 18)

Then MLP: `ReLU` hidden layers (default **256, 128**) → 1 logit → **sigmoid** = `P(me wins)`. Draw labels are 0.5.

**Set architecture** (`train_value.py --arch set`; JSON `"arch": {"kind": "set", "set_unit", "set_loc", "set_hand", …}`). Opt-in; default remains the flat MLP. Same layout-v3 inputs, embeddings, and folded `W_f`. Empty board/hand slots (id 0 / zeros from `encode.rs`) still run through the shared encoders — they are not masked.

1. **Unit encoder φ** (shared by all 18 board slots): `[card_emb(id) (+ W_f · feat), slot_dense(18)]` → Linear → ReLU → Linear → ReLU. Width `--set-unit` (default **32**). Board order is me then opponent, location-major then space, so own spaces at location `l` are slots `l·3 .. l·3+2` and opponent spaces are `9 + l·3 ..`.
2. **Location block ψ** (shared by the 3 locations): `[sum φ over own 3 spaces, sum φ over opp 3 spaces, loc_emb(l) (+ W_f · feat), loc_dense(8)]` → Linear → ReLU. Width `--set-loc` (default **64**). The three location vectors are concatenated in order (locations are not pooled).
3. **Hand encoder χ** (shared by own 10 hand slots): `[card_emb, hand_dense(6)]` → Linear → ReLU, width `--set-hand` (default **32**); pool **sum and max** → 64. **Opp known hand ω** (shared by 10 slots): `[card_emb, opp_hand_dense(3)]` → Linear → ReLU (same width); sum+max pool. Unknown opp-hand slots are id 0 / zeros and still go through ω.
4. **Rest:** own-deck / own-gy / opp-gy / legendary bags (id 0 skipped) and global dense, exactly as the flat net.
5. **Trunk:** concat `[ψ_0, ψ_1, ψ_2, hand_sum, hand_max, opp_sum, opp_max, bags, globals]` → MLP `--hidden` (smoke default **128,64**) → 1 logit. `--residual` is unchanged.

**Set2** (`train_value.py --arch set2`; JSON `"kind": "set2"` plus `set_pair`). Same φ / χ / ω / trunk as set. ψ input per location is `[sum φ own, max φ own, sum φ opp, max φ opp, sum_ij ρ(φ_own_i, φ_opp_j), max_ij ρ(φ_own_i, φ_opp_j), loc_emb, loc_dense]`. ρ(a, b) = ReLU(Linear([a, b])) with width `--set-pair` (default **32**), shared across the 9 own×opp pairs at a location. Max is element-wise after ReLU, same as hand pooling. Empty slots still run through φ and all 9 ρ pairs; Rust caches φ/χ/ω of an empty slot and ρ of two empty slots.

Flat nets omit `arch.kind` (or may set `kind: "flat"`). `--init` refuses mixing flat, set, and set2. `loop.py` passes `--arch` / `--set-unit` / `--set-loc` / `--set-hand` / `--set-pair` through to `train_value.py` when given; loop defaults are unchanged (flat).

Layer shapes at the defaults (`E=8`, layout v3, `set_unit=32`, `set_loc=64`, `set_hand=32`, hidden `128,64`):

| layer | weight |
|---|---|
| φ₀ | `[32, E+18]` |
| φ₁ | `[32, 32]` |
| ψ | `[64, 2·32 + E + 8]` (set2: `[64, 4·32 + 2·32 + E + 8]`) |
| ρ (set2) | `[32, 2·32]` |
| χ | `[32, E+6]` |
| ω | `[32, E+3]` |
| trunk₀ | `[128, 3·64 + 64 + 64 + 4E + 72]` = `[128, 424]` at `E=8` |
| trunk₁ | `[64, 128]` |
| out | `[1, 64]` |

Rust folds φ/χ/ω embeddings and trunk bag columns at load, same as the flat `W1` fold. `ValueNet::value` / `value_residual` / matrix-net / wasm load paths dispatch on `kind` and stay bit-identical for flat JSON.

**Residual** (`--residual`): the exported logit is `logit(clamp(hand_eval, 1e-4, 1−1e-4)) + net(x)`. The last layer is initialised to zero so an untrained residual net equals the hand-written eval. `net.json` stores `"residual": true` and `"residual_base": "eval_v1"` or `"eval_v2"` — the eval version that produced the shard `hand_eval` baseline. Missing `residual_base` is **eval_v1** (pre-mana weights), so existing residual nets (including `wasm/nets/strongest.json`) stay pinned. At Rust inference, `leaf_value` adds `logit(evaluate_weighted(..., residual_base.weights()))` for that same leaf state and seat; it does **not** use the matrix `mana` / Default weights. A net without `"residual"` behaves as today. Eval versions: **eval_v1** is the frozen weights before `max_mana` / `bonus_next_round`; **eval_v2** is the current `EvalWeights::default()` (those terms at 0.04 and 0.013). Plain matrix and greedy use eval_v2. Datagen writes `hand_eval.npy` with **eval_v1 by default** (`--hand-eval v2` to opt in) so `loop.py` can keep fine-tuning residual nets on a sliding window of older shards without a retrain. Matrix search inside datagen may still use eval_v2; only the stored baseline is pinned.

Python (`py/value_arch.py`) and Rust (`engine/src/bot/net.rs`) implement this function. At Rust load time, features are folded into the embedding tables **indexed by the current db vocabulary**: a card the net was trained on gets `emb[its trained index] + W_f·feat`; a card the net never saw gets `emb[<unknown>] + W_f·feat(card)`. Then each embedding row is multiplied by the matching `W1` slice so eval is still **row lookups + `dense × W1_dense` + the remaining layers** (inference cost stays ~the same as v1). v1 nets skip `W_f` and encode with the v1 dense layout. v2 nets encode with 4-wide hand slots and no opponent-hand block. v3 adds own-hand deltas and reserved opponent-hand slots (same `emb_hand` table).

## `net.json`

```
format_version: 1
residual: true                                    # omitted unless --residual
residual_base: "eval_v1" | "eval_v2"              # residual only; missing → eval_v1
encoding: { layout_version, dense_len, ids_len, n_board, … }
vocab: [string]
  arch: { emb, hidden: [256, 128], f_card, f_loc }   # f_* on v2+; kind omitted = flat
  # set: arch.kind = "set", set_unit, set_loc, set_hand
  # set2: arch.kind = "set2", plus set_pair
features: { card: [names], loc: [names] }         # v2+; W_f mapped by name at load
weights:
  emb_board, emb_loc, emb_hand, emb_deck, emb_own_gy, emb_opp_gy, emb_leg   # [V, E]
  W_f_card, W_f_loc   # v2+, [E, F]
  # set: phi, psi, chi, omega  (arrays of {w, b}); set2 adds rho
  layers: [ { w: [out, in], b: [out] }, … ]  # flat = first MLP; set = trunk
meta: { training data, metrics, … }
```

`ValueNet` loads **v1, v2, and v3**. It refuses only a layout it does not know, or dense/ids lengths that do not match that layout. v2/v3 with `W_f` needs a card db so features can be folded.

Shards (~200k rows) under `--out/NNNNNN/`: `dense.npy`, `ids.npy`, `game_id.npy`, `round.npy`, `seat.npy`, `label.npy`, `hand_eval.npy`, `search_value.npy`, `truncated.npy`, `deck_origin.npy`, `opp_origin.npy`, `package_assembled.npy`, `shard.json`, and for v2+ `card_features.npy` `[vocab, F_card]`, `loc_features.npy` `[vocab, F_loc]` (rows for non-locations / non-cards are zero) plus feature names in `shard.json`. Origin codes: 0 starter, 1 meta, 2 themed, 3 random (own seat / opponent). `package_assembled` is 1 when a themed seat has seen ≥2 theme-payoff and ≥2 theme-enabler cards in its hand, board, or graveyard at that Plan snapshot. `search_value` is the root matrix value (`pᵀ A q` from `me`'s view, in `[0, 1]`) of that seat's `plan` call; NaN when the policy has no search value (greedy/random). Old shards without `search_value.npy` still load (rows fall back to `label`). `shard.json` records `"eval": "eval_v1"` by default (`hand_eval.npy` from `EvalWeights::v1()`). `--hand-eval v2` writes `"eval": "eval_v2"`. Old shards without that field are treated as **eval_v1**. Mixed eval versions in one `--data` dir are refused. The net input layout (`encode.rs`) is unchanged.

`--policy-data` (default **off**) adds per-play mixed-strategy targets for a later policy net. `Policy::last_mix` is `None` by default; `MatrixPolicy` stores the final row set and row mix after `keep_shorter_tied_rows` and oracle rows (the `mine` / `p` that `pick_row` sees). Empty-plan early returns store `[[], [1.0]]`. For each seat and round, legal root plays plus any mix-plan play missing from that set get a row. `target(play) = Σ_k p_k · [play ∈ plan_k]`. Files (only when the flag is on):

| file | dtype | shape | meaning |
|---|---|---|---|
| `policy_row.npy` | i64 | `[M]` | shard-local sample-row index of this decision |
| `policy_ids.npy` | u16 | `[M, 2]` | `acting_card`, `target_card` (shard vocab; 0 = none) |
| `policy_dense.npy` | f32 | `[M, D]` | see `dense_fields` |
| `policy_target.npy` | f32 | `[M]` | mix mass on plans containing this play, in `[0, 1]` |
| `policy_decision.npy` | i64 | `[M]` | decision index within the shard (group rows) |
| `policy_svp.npy` | f32 | `[M]` | `score_vs_pass` of this singleton (same eval/net as the deciding policy); NaN when `in_legal=0`. Offline baseline for `rank_anchors`. Computed after `plan()` on the cloned state, so the policy RNG is not touched. |

`acting_card`: Unit/Spell = the hand card's vocab id; Move = the moving unit's card id. `target_card`: first `Target::Char` target's card id, else 0. Dense fields (`D = 22`): `kind_unit`, `kind_spell`, `kind_move`; `loc_0..2` and `space_0..2` (from `l`/`s` for Unit/Move, zeros for Spell); first-target kind `tgt_none`, `tgt_own_char`, `tgt_opp_char`, `tgt_own_barrier`, `tgt_opp_barrier`, `tgt_space`; first-target `tgt_loc_0..2`; `n_targets`; `n_choices`; `cost` (engine `card_cost` for that hand card, 0 for Move); `in_legal` (1 if the play was a root `legal_plays` entry). `shard.json` then includes `"policy": {"dense_len": D, "ids_len": 2, "dense_fields": [...], "ids_fields": [...], "svp": "policy_svp.npy"}`. No policy files and no `policy` key when the flag is off.

### Policy net (`train_policy.py`)

`py/train_policy.py` trains a small dual-tower net on those rows and exports JSON (`"kind": "policy"`) for `matrix@pnet=<path>`.

- **State input:** the linked sample's `ids`/`dense` (`policy_row`), encoded with `value_arch.ValueNet.concat_x` (embeddings + folded static card features; layout from the shard, typically v3). Loader keeps one state row per sample (ids as uint16) and a global `sample_idx` per play; the trunk runs once per decision and `h_s` is gathered onto that decision's plays.
- **Play input:** `policy_ids` (acting, target) through the same card embedding + `W_f_card`, concatenated with `policy_dense` (22).
- **Arch (defaults):** emb 8; state trunk 128→64 (`h_s`); play tower 64 (`h_p`); head MLP on `[h_s, h_p, h_s*h_p]` → 64 → 1 logit. Flags `--emb`, `--trunk`, `--play`, `--head`. `play` must equal `trunk[-1]`.
- **Loss:** per-decision softmax cross-entropy against `target / Σ target` within `policy_decision`, grouped with `index_add` so a decision is never split across a batch. Decisions whose targets sum to 0 are skipped. Optional `--bce-weight` (default 0) adds a per-row BCE on the raw target.
- **Val:** `split_by_game` hashing (`mix64(gid ^ mix64(seed)) % 10 == 0`), plus `--val-data DIR` like `train_value`. Per-decision, averaged: cross-entropy; `recall@K` for K = 4, 8, 12 (share of target mass in the top-K ranked plays; ties keep row order); the same `recall@K` for `policy_svp` ranking and for a random order. Prints a table net vs svp vs random.
- **Export / parity:** JSON includes vocab, layout, arch sizes, weights, and static feature names/`W_f` when present. After training, `pnetcheck` (a sibling of `netcheck`) must match Python logits within `1e-3` (absolute; logits are unbounded) on 2000 val rows. `python py/train_policy.py --selftest` proves the ok and injected-perturbation fail paths without cargo.
- **Bot:** `rank_anchors` uses `PolicyNet::logits` when `pnet=` is set and `anchors>0`; both seats. Unset is bit-identical. Inference lives in `engine/src/bot/pnet.rs`; `encode_policy_play` is shared with datagen.

```
python py/train_policy.py --data data/smoke --out nets/pgen0.json --epochs 10 --device cpu
python py/train_policy.py --selftest
cargo run --release --bin pnetcheck -- --net nets/pgen0.json --data data/smoke --rows 2000
```

`py/loop.py --train-policy` (default off) trains `nets/pgenK.json` after the value net on training-window dirs that contain policy shards (`policy_row.npy`), fine-tuning `nets/pgen{K-1}.json` when it exists; if none qualify it prints a skip line and continues. Loop `--val-data` goes only to `train_value.py`; optional `--policy-val-data DIR ...` is forwarded to `train_policy.py` as `--val-data` (each dir must have policy shards or loop exits before datagen). `--policy-net PATH` appends `pnet=PATH` to both datagen specs.

### Bootstrapped training targets

`Policy::last_value` is `None` by default. `MatrixPolicy` stores the solved-root game value after each `plan` (pooled `pᵀ A q`, or the per-world / per-hand mix). Datagen records that value on the Plan snapshot taken just before `pa.plan` / `pb.plan`.

`train_value.py --target` (default `outcome` = today's win/loss bit):

| `--target` | training y |
|---|---|
| `outcome` | `label.npy` |
| `mix` | `W · search_value + (1−W) · label` (`--mix W`, default 0.5) |
| `lambda` | per seat and `game_id`, walking backwards: `G_T = label`, `G_t = (1−L)·v_{t+1} + L·G_{t+1}` where `v` is the **next** row's `search_value` (`--lambda L`, default 0.75) |

Rows with NaN `search_value` fall back to `label`. Validation logloss/AUC stay against the true outcome, so runs remain comparable.

```
python py/train_value.py --data data/smoke --out nets/smoke.json --epochs 5 --device cpu --id-dropout 0.2
python py/train_value.py --data data/smoke --out nets/mix.json --target mix --mix 0.5 --device cpu
python py/train_value.py --data data/smoke --out nets/lam.json --target lambda --lambda 0.75 --device cpu
python py/train_value.py --data data/smoke --out nets/res.json --target lambda --lambda 0.75 --residual --device cpu
python py/train_value.py --data data/smoke --out nets/set.json --arch set --emb 8 --hidden 128,64 --device cpu
python py/train_value.py --data data/smoke --out nets/set2.json --arch set2 --emb 8 --hidden 128,64 --device cpu
```

`py/loop.py` passes `--target`, `--mix`, `--lambda`, `--residual`, and `--arch` / `--set-unit` / `--set-loc` / `--set-hand` / `--set-pair` through to training. Defaults are unchanged (`outcome`, no residual, **flat**). `--residual --init` of a non-residual net is refused (retrain from scratch, like a v1 net into v2). `--init` of a flat net into `--arch set` or `--arch set2` (or mixing set and set2) is refused. The first residual generation in the loop needs `--no-init` so training does not load the prior non-residual checkpoint.

## Commands

```
cargo test --release --workspace
cargo check -p kestrel-wasm --target wasm32-unknown-unknown

cargo run --release --bin datagen -- --games 300 --threads 4 --seed 1 --out data/smoke --worlds 4 --cands 8
python py/train_value.py --data data/smoke --out nets/smoke.json --epochs 5 --device cpu --id-dropout 0.2
cargo run --release --bin matchup -- --a matrix-net:nets/smoke.json --b matrix --games 50 --seed 1 --threads 1
```

`matchup` / `datagen` accept `--a`/`--b` `random|greedy|matrix|matrix-net:<path>` and `--threads N` (default: available parallelism). `matchup` deal seeds are paired by default (`--pairing on`: games `2k`/`2k+1` share `seed + k` with seats swapped; `--pairing off` is `seed + g`). Policy seeds stay per-game. Outcomes are identical for any thread count. `matchup --sprt ELO0,ELO1` is a pair-score GSPRT (`--alpha`/`--beta` 0.05, `--max-games` 3000, `--chunk` 100 pairs). `--results-csv PATH` appends one row per run for `python py/elo.py`.

`datagen` also: `--decks starter|random|mix` (default mix), `--deck-mix meta=W,themed=W,random=W[,starter=W]` (overrides `--decks`), `--same-category P` (default 0.8: both seats share a mix category; otherwise independent), `--deck-pool DIR` (default `decks/meta`), `--coverage FILE` (previous `report.json`; weights random/themed cards by `1/sqrt(1+seen)`), `--min-card-count N` (default 500; list cards below that many hand/board positions), `--print-tags`, `--deck-info closed|open`, `--max-rounds R`, `--layout 1|2|3` (default 2), `--hand-eval v1|v2` (default **v1**: stored `hand_eval.npy` baseline; matrix search still uses eval_v2), `--worlds/--cands` (defaults 8×12). Truncated games (hit `--max-rounds` with no outcome) get label 0.5 and `truncated=1`.

`--layout 1|2|3` (default **2**) selects the encoder. Layout 1 writes v1 dense (406) and skips feature matrices so `--decks mix --layout 1` stays byte-identical to main's `.npy`. Layout 2 writes v2 dense (460) plus `card_features.npy` / `loc_features.npy`. Layout 3 writes v3 dense (510: 6-wide own-hand slots plus 3-wide opponent-hand slots) and the same feature matrices. Old shards still train a net of that layout. Mixed-layout shard dirs are refused.

`--policy-data` (default off) writes the policy-play files above (including `policy_svp.npy`). `py/loop.py --policy-data` passes it through. `--train-policy` / `--policy-net` are also default off. The datagen summary line is unchanged unless `--policy-data` is on, in which case it appends `, N policy rows`.

### Sibling ranking (`--siblings`)

Search picks a move by **ordering the leaves of one root**, not by knowing who is ahead in unrelated games. Datagen can emit that ranking signal without changing the game or the normal shards.

`datagen --siblings GxG` (for example `3x3`; default **off**). After both plans are chosen and before the round resolves, with probability `--sib-prob P` (default 1.0) it takes up to G own plans per seat (the plan played, plus G−1 distinct rows drawn uniformly from that seat’s final `last_mix`) and resolves every pair from the true state with one shared chance seed. Skip the root if a seat has only one distinct candidate. Each non-terminal leaf is labelled by one cheap search per seat (`--sib-search`, default `worlds=2,cands=8`, the self-play net, the same deck info as the game): target for seat p is `(value_p + 1 - value_opp) / 2`. Terminal leaves get 1 / 0 / 0.5 and a flag; they are stored with features so identity tests can re-resolve them, but training skips them. Rows are always layout 3, both seats. Written next to the normal shard as `sib_*.npy` (`sib_dense`, `sib_ids`, `sib_target`, `sib_value`, `sib_value_opp`, `sib_game_id`, `sib_round`, `sib_seat`, `sib_root`, `sib_own_plan`, `sib_opp_plan`, `sib_terminal`, plus `sib_hand_eval`, `sib_chance`, `sib_roots.json`). The sibling RNG is a dedicated stream; **normal shards stay byte-identical** with and without `--siblings`. The summary line adds sibling rows, time share, and leaves/s.

`train_value.py --siblings` trains on those files (mmap; groups stay together in a batch):

- **Level** (`--sib-level W1`, default 1.0): BCE vs the search target.
- **Rank** (`--sib-rank W2`, default 5.0): per `(root, seat, opponent-plan)` group, sum of squared centred errors divided by the sum of `(n_g − 1)` over the batch, so a group of 3 has twice the weight of a group of 2.
- **`--sib-ratio R`** (default 1.0): sibling rows per normal row in each step. The sibling stream continues across epochs (wraps and reshuffles a pass) so a surplus of sibling rows is all seen.
- **`--sib-data DIR`**: extra dirs that supply only sibling rows; their normal rows are excluded from the normal loss. `--data` dirs without `sib_*.npy` are fine when `--sib-data` has them. Vocab is checked on both.

The game-level train/val split (hash of `game_id`) applies to sibling rows too. With `--siblings`, the best epoch is the weighted validation sum `normal BCE + W1 · sibling BCE + W2 · rank error` (the same mix as training). Every epoch prints those parts and the within-root correlation. Works with `--arch set`, layout 3, `--full-view` (partner = the other seat of the same leaf), `--residual`, from scratch and with `--init` (init json supplies arch / emb / hidden / set_*). `--siblings` is refused on non-layout-3 shards.

Leaf search on a sibling grid **reseeds** the two policies to the same two seeds before every leaf, so search noise is shared. `sibeval teacher-noise --roots N --repeats 8` reports the between-sibling variance of (one search − mean of 8) before (advancing RNG) and after (shared seeds).

Yardstick (`engine/src/bin/sibeval.rs`):

```
cargo run --release --bin sibeval -- gen --roots N --plans 5 --playouts K --out DIR
cargo run --release --bin sibeval -- score --data DIR --nets a.json,b.json
```

`gen` self-plays to a random round 2–7 (open lists, `worlds=4,cands=12`), picks one seat, 5 own plans (the two largest mix weights plus three random candidates of a `worlds=4,cands=24,anchors=12` search) against the other seat’s chosen plan, resolves, then K play-outs per leaf (`worlds=2,cands=8` both seats). Play-out k shares chance seed, policy seeds, and shuffle draws across siblings of a root; decks are reshuffled and unrevealed locations redrawn per play-out. Stores both seats’ layout-3 rows and the K results. `score` reports the noise-corrected within-root correlation, slope, prediction sd, RMSE of the root mean, and 95% bootstrap intervals over roots, including the difference vs the first net. Layout 3 and layout 4 nets both score from the stored rows (layout 4 via `join_layout4`). True variance of a root = sample variance of sibling play-out means minus two-way (no interaction) residual variance / K. Pooled correlation = mean covariance / sqrt(mean prediction variance × true variance).

`py/loop.py` pass-through, default off: `--datagen-siblings`, `--sib-prob`, `--sib-search`, `--siblings`, `--sib-level`, `--sib-rank`, `--sib-ratio`, `--sib-data`.

`--decks mix` is still 50% both-starter / 50% both-random (legacy, byte-identical `.npy` with `--layout 1`). `--deck-mix` is the training mix: community lists, themed random, and fully random. Per game the first seat is drawn from the mix weights; with probability `--same-category` the second seat uses the same category.

`matchup --deck-pool DIR` deals both seats independently from that pool; seat-swapped pairs share the two lists (`g` and `g^1`). Closed `OppPrior.known_decks` is then the pool plus the two starter decks.

### Themed random decks

`themed_deck` tags every collectible card from the data (not a hand list): own alignment (`good`/`evil`/`neutral`); every trigger event (`reveal`, `death`, `discard`, `damaged`, `moved`, `barrierDamaged`, `entersHand`, …); every effect op (`discard`, `summon`, `draw`, `move`, `heal`, `buff`, `destroy`, …); keyword traits (`trample`, `defender`, `snipe`, …); and any alignment a selector filter refers to. `datagen --print-tags` prints tag → card-count and the payoff↔enabler table.

**Payoff** = a triggered ability *on* event X. **Enabler** = an op that *causes* X. Mapping (`EVENT_ENABLERS` in `engine/src/bot/decks.rs`):

| payoff event | enabler ops |
|---|---|
| discard, discarded, firstDiscardEachRound | discard |
| death | destroy, damage |
| deathOrDiscarded | destroy, damage, discard |
| moved | move |
| damaged, survivedDamage, barrierDamaged, damagesBarrier | damage |
| healed | heal |
| kill | destroy, damage |
| entersHand | addToHand, draw, returnToHand |
| entersPlay, filled, enterFromGraveyard | summon |
| wouldBeDrawn | draw |

`damage` counts as a death enabler because lethal damage is how most units die. Reveal / played / combat / round-start are not in this table: they are not caused by another card's op.

A themed deck: pick a random Legendary. Theme = that card's mechanic tags plus its alignment; if it has no mechanic tags, a random mechanic tag that at least 6 deck cards share. Draw 8 cards by weighted sampling without replacement (weight = `(1 + shared theme tags) / sqrt(1 + seen)` when `--coverage` is set; zero-overlap cards skipped), then 4 fillers from the rest (coverage-weighted). Then repair:

- For each payoff event in the 25-card list, require at least `max(3, payoff copies)` enabler copies (legendary = 1 copy, others = 2). Swap fillers for enablers, or drop a non-legendary payoff, until it holds (legendary-only payoffs with an empty enabler pool are left as-is).
- Mana curve on the 12: at least 4 cost ≤ 2, at most 3 cost ≥ 7, by resampling fillers. The `--deck-mix` random bucket uses the same curve (`playable_random_deck`); legacy `--decks mix` still uses unconstrained `random_legal_deck`.

Always a legal 1+12 list. The theme is stored on the shard's per-game deck object (`p0_theme` / `p1_theme`). Review origin labels: `meta:<file>`, `themed:<legendary>`, `random`, `starter:<name>`. `train_value.py` reports val logloss/AUC/Brier and a 10-bucket calibration table per own-origin, per (own, opponent) pair, and themed split by `package_assembled`.

Later generations:

```
python py/loop.py --gen K --games N --threads T
python py/loop.py --gen K --games N --threads T --gate-sprt 0,20
python py/loop.py --gen K --games N --threads T --policy-data --train-policy
python py/loop.py --gen K --games N --threads T --policy-data --train-policy --policy-net nets/pgen0.json
python py/elo.py nets/results.csv
```

Gen 0 is matrix vs matrix; gen K>0 is `matrix-net:nets/gen{K-1}.json` on both seats. `--selfplay-net PATH` overrides that with `matrix-net:PATH` on both seats (useful when gen K−1 lost its gate but a stronger net is still on disk). Optional `--datagen-a-opts` and `--datagen-b-opts` append a PolicySpec `@key=val,...` suffix to that seat only (e.g. `--datagen-a-opts oracle=2` → `matrix@oracle=2` or `matrix-net:…@oracle=2`); each run records the resolved A/B specs in `nets/datagen_specs.csv`. Trains on the last `W=3` generations. Datagen uses `--deck-mix meta=0.5,themed=0.33,random=0.17`, `--same-category 0.8`, `--deck-pool decks/meta`, and `--layout 2` unless overridden. `--id-dropout` (default `0.2`) is passed to `train_value.py`. A v1 `--init` net into a v2/v3 run is refused (retrain from scratch). A v2 `--init` into a `--layout 3` run is migrated (zero new W1 columns). Gen K>0 passes `--coverage data/gen{K-1}/report.json` when that file exists. Fine-tunes (`--init`) use `--finetune-lr` (default `3e-4`); gen 0 uses `--lr` (default `1e-3`). `--emb` / `--hidden` / `--weight-decay` default to `train_value.py`'s values, or to the init net when `--init` is set and they are omitted.

Gates (`--seed 1`, paired deals): vs matrix and vs greedy on the starter decks (ladder-comparable), plus vs matrix on `--deck-pool`. Every gate passes `--results-csv nets/results.csv`. `--gate-sprt ELO0,ELO1` runs the vs-matrix (best-so-far baseline) gate as an SPRT instead of a fixed `--gate-games` (default 400) matchup. Appends `nets/ladder.csv` including `vs_matrix_meta_wr,lo,hi` and, at the **end** of the header only, pair-score / rho / Elo / SPRT columns for vs-matrix. Existing ladder files stay readable (`append_ladder` maps by name). Datagen is unchanged.

Measured pairing: `matchup --a matrix --b greedy --games 400 --seed 1` (default pairing) had **ρ = −0.149** and pair score 0.7013 [0.6614, 0.7411] vs unpaired Wilson on the same run of 0.7000 [0.6534, 0.7428]. That rho is weaker than the −0.3 to −0.5 rule of thumb; see [bot.md](bot.md) for the game-count table.

Windows PowerShell: see `py/README.md`.

## Candidate generation

`MatrixPolicy.value: Option<Arc<ValueNet>>` scores **payoff-matrix leaves** with the net. Greedy / noisy candidate generation still uses the hand-written eval unless `value_for_candidates` is set (default **off**). Measure before turning it on. A residual net.json adds the hand-eval logit on that leaf; a zero-initialised last layer therefore plays as plain `matrix`. **Layout 4 refuses `value_for_candidates`:** combining them would score the real root; `plan` panics and `build_policy` returns an error.

## Honesty

The smoke net is a plumbing check. It is **not** a strength claim. `train_value.py` runs a Rust/Python parity check (max abs diff `1e-4`; lengths must match) and perturbs the **output bias** so the fail-path does not depend on a live ReLU. `python py/train_value.py --selftest` proves both branches without cargo, for **flat, set, and set2** archs, plus `--init` mixing refusal.

Datagen plays games in batches of 2,000 (RAM-bounded), writes shards as they fill, and prints per-batch progress. `.npy` output is independent of `--threads` and batch size for a given seed.

## Sibling ranking smoke (this PR)

`--init wasm/nets/strongest.json` refused: net vocab 261 vs current db/shards 262 (a new card). Trained **from scratch** with the same arch (set, emb 8, hidden 128,64, residual). Not a strength claim.

| check | result |
|---|---|
| `cargo test --release --workspace` | 0 failed; `rulefast_identity` unchanged |
| `cd py && python -m pytest -q` | 109 passed (then +1 for `u64_to_i64`) |
| `python py/train_value.py --selftest` | ok |
| `cargo check -p kestrel-wasm --target wasm32-unknown-unknown` | ok |
| `sibeval gen` 150 roots, 24 play-outs, 2 threads | **150 roots, 745 leaves**, 3059 s |
| `sibeval score` `wasm/nets/strongest.json` | corr **0.690** 95% [0.577, 0.780] (brief expected ~0.66 ± 0.06) |
| datagen 1500 games, `--siblings 3x3`, `worlds=2,cands=8`, layout 3, seed 99 | **27820** samples, **233084** sib rows, **116542** leaves, 0.46 games/s, 20.0 leaves/s, 3262 s |

Four from-scratch nets, 8 epochs, CPU, same split. Yardstick = the 150-root sibeval set (noise-corrected within-root corr). Δ vs (a) is a 1000-bootstrap over roots.

| net | val logloss | val sib rank / corr | sibeval corr | 95% | Δ vs (a) |
|---|---:|---:|---:|---|---|
| strongest.json (live) | — | — | **0.690** | [0.577, 0.780] | — |
| (a) normal rows only | 0.5969 | — | 0.601 | [0.457, 0.725] | — |
| (b) + level 0.5 | 0.5972 | 0.0067 / 0.6055 | 0.583 | [0.438, 0.700] | −0.019 [−0.073, +0.031] |
| (c) + rank 1.0 | 0.6010 | 0.0068 / 0.6038 | 0.604 | [0.464, 0.720] | +0.003 [−0.047, +0.050] |
| (d) level 0.5 + rank 1.0 | **0.5820** | 0.0065 / 0.6186 | **0.616** | [0.479, 0.723] | +0.014 [−0.033, +0.066] |

(b)–(d) did **not** beat (a) outside noise: (d) is a small point-estimate win, CIs cover 0. 300 paired games, `(d)` vs `strongest.json`, `worlds=4,cands=24,anchors=12`, `--deck-pool decks/meta`, seed 11: A 109 / B 191, pair score **0.3633** [0.3162, 0.4105], Elo **−97** [−134, −63]. Expected: 8-epoch scratch net vs the live net.

## Measured in this PR (smoke only)

Commands and numbers are from this workspace (`--release`). **Not a strength claim.** Same 4000-game layout-v3 shard, same seed/split, `--emb 8 --hidden 128,64 --weight-decay 1e-3 --target lambda --lambda 0.75 --residual --id-dropout 0.2`, no `--init`.

| check | result |
|---|---|
| `cargo test --release --workspace` | 0 failed; `statics_exactness` hashes unchanged; existing flat JSON (`kind` omitted) still loads |
| `cd py && python -m pytest -q` | 48 passed |
| `python py/train_value.py --selftest` | ok both archs: unperturbed diff 0; bias perturb ~0.12; `--init` mix refused |
| datagen 4000 games, `matrix@worlds=4,cands=12`, seed 1, `--deck-mix meta=0.5,themed=0.33,random=0.17 --deck-pool decks/meta --layout 3` | **78858** samples, 0 truncated, **4.68 games/s**, 855.31s |
| flat vs set (same data/seed/split) | see table below |
| sabotage: unique φ on board slot 0 in Rust only | parity **fails** (max abs **0.019** on 64/64 rows); restored max abs **1.16e-7** |
| `matchup` 400 paired, `matrix-net:<set>@worlds=4,cands=12` vs `<flat>`, `--deck-pool decks/meta`, seed 1 | A (set) **217** / B (flat) **183**; pair score **0.5425** [0.5004, 0.5846]; Elo **+30** [0.3, 59]; median plan **62.18 ms** (set) vs **39.53 ms** (flat). Noisy; no claim. |

Flat vs set on the same 78858 rows (val 8676, seed 0 split):

| | params | best epoch | val logloss | AUC | acc | brier | parity max abs | forward median | `value` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| flat | 139305 | 13 (stop 16) | **0.5726** | 0.7677 | 0.6840 | 0.1964 | 3.55e-7 | **8.41 µs** | 10.90 µs |
| set (`32/64/32`) | **90185** | 14 (stop 17) | 0.5737 | 0.7657 | 0.6865 | 0.1969 | 2.40e-7 | 45.19 µs | 47.55 µs |

Set did **not** beat flat logloss on this smoke (Δ +0.0011). ~35% fewer params; ~5.4× slower folded `forward` (set still allocates scratch per eval). Hand-eval baseline: logloss 0.6450 / AUC 0.7192. `loop.py` only forwards `--arch` / `--set-*` when given; defaults stay flat.
