//! Self-play sample generation for the value net.

use std::collections::HashSet;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::Instant;

use serde_json::json;

use crate::bot::candidates::score_vs_pass;
use crate::bot::decks::{
    self, card_roles, load_deck_pool, load_starter_decks, playable_random_deck, resolve_pool_dir,
    themed_deck, CardRoles, Coverage, DeckMix, MixBucket, NamedDeck,
};
use crate::bot::encode::{
    dense_len_for, encode_layout, ids_len_for, layout_json_for, Obs, Vocab, DENSE_LEN, IDS_LEN,
    LAYOUT_VERSION, LAYOUT_VERSION_V1, LAYOUT_VERSION_V2,
};
use crate::bot::eval::{evaluate_weighted, EvalVersion, EvalWeights};
use crate::bot::net::ValueNet;
use crate::bot::par::parallel_map;
use crate::bot::pnet::encode_policy_play;
use crate::bot::review::{
    self, origin_code, origin_kind, origin_label, DeckOrigin, GameReview, ReportMeta,
};
use crate::bot::{build_policy, DeckInfo, OppPrior, PolicySpec, WeightedLists};
use crate::db::{CardDb, CardId};
use crate::npy;
use crate::plan::{legal_plays, Plan, PlanState, Play};
use crate::record::{self, Record};
use crate::rng::Rng;
use crate::snapshot;
use crate::state::{Outcome, Phase};

pub use crate::bot::review::record_game_indices;

pub const SHARD_ROWS: usize = 200_000;
/// Games played before draining into the shard buffer. Bounds RAM on long runs;
/// output is independent of this value (games are still written in index order).
pub const GAME_BATCH: usize = 2_000;

#[derive(Clone, Debug)]
pub struct DatagenConfig {
    pub games: u64,
    pub threads: usize,
    pub seed: u64,
    pub out: PathBuf,
    pub a: PolicySpec,
    pub b: PolicySpec,
    pub worlds: usize,
    pub cands: usize,
    pub decks: DeckMode,
    /// When set, overrides `--decks`. Each seat is drawn independently.
    pub deck_mix: Option<DeckMix>,
    /// Community lists for the `meta` mix bucket (`--deck-pool`, default `decks/meta`).
    pub deck_pool: PathBuf,
    /// Probability both seats share a mix category. Only used with `--deck-mix`.
    pub same_category: f32,
    /// Previous `report.json`; weights random/themed sampling by 1/sqrt(1+seen).
    pub coverage: Option<PathBuf>,
    /// Report cards with fewer than this many hand/board positions.
    pub min_card_count: u64,
    pub deck_info: DeckInfo,
    pub max_rounds: u32,
    pub cards: PathBuf,
    pub shard_rows: usize,
    pub batch_games: usize,
    /// If set, play only this game index (same seeds/decks as in a full run).
    pub only_game: Option<u64>,
    /// Save this many whole-game records, spread evenly (`i * games / records`).
    /// `0` writes none. CLI default is 50.
    pub records: u64,
    /// Encoder layout: 1 = v1 dense (406, no feature matrices), 2 = v2 (460), 3 = v3 (510).
    /// Default stays 2 so a running v2 training queue is not surprised.
    pub layout: u32,
    /// Eval version written to `hand_eval.npy` / `shard.json`. Default
    /// [`EvalVersion::V1`] so residual fine-tunes on a sliding window of older
    /// shards stay aligned. Matrix search still uses `EvalWeights::default()`
    /// (eval_v2). `--hand-eval v2` opts into recording eval_v2.
    pub hand_eval: EvalVersion,
    /// When set, record per-play mixed-strategy targets for a later policy net.
    /// Off by default; shards then have no `policy_*` files and no `policy` key.
    pub policy_data: bool,
    /// Per-seat probability of replacing the search plan with a uniform draw
    /// from `last_mix()`. `0` is off (byte-identical to no exploration).
    pub explore: f64,
    /// Weighted closed-deck prior file. `None` keeps today's known-deck path.
    pub prior_file: Option<PathBuf>,
    /// `Some((G0, G1))` emits a sibling grid each round with probability
    /// [`Self::sib_prob`]. `None` (default) is off: no `sib_*.npy`, same RNG
    /// streams as today, byte-identical normal shards.
    pub siblings: Option<(usize, usize)>,
    /// Per-round probability of emitting a sibling grid. Default 1.0. Only
    /// draws from the sibling RNG stream, so `0` with `siblings: Some` still
    /// leaves normal shards byte-identical to `siblings: None`.
    pub sib_prob: f64,
    /// Leaf-search options for sibling targets. Default `worlds=2,cands=8`.
    pub sib_search: crate::bot::matrix::MatrixOptions,
}

pub use crate::bot::pnet::{
    POLICY_DENSE_FIELDS, POLICY_DENSE_LEN, POLICY_IDS_FIELDS, POLICY_IDS_LEN,
};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DeckMode {
    Starter,
    Random,
    Mix,
}

impl DeckMode {
    pub fn parse(s: &str) -> Result<Self, String> {
        match s {
            "starter" => Ok(Self::Starter),
            "random" => Ok(Self::Random),
            "mix" => Ok(Self::Mix),
            other => Err(format!("--decks {other}: want starter|random|mix")),
        }
    }
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Starter => "starter",
            Self::Random => "random",
            Self::Mix => "mix",
        }
    }
}

fn decks_arg(cfg: &DatagenConfig) -> String {
    match cfg.deck_mix {
        Some(mix) => mix.as_arg(),
        None => cfg.decks.as_str().to_string(),
    }
}

pub struct DatagenStats {
    pub games: u64,
    pub samples: usize,
    pub truncated: u64,
    pub budget_hits: u64,
    pub max_triggers_per_round: u32,
    pub games_per_s: f64,
    pub samples_per_s: f64,
    pub shards: usize,
    pub policy_rows: usize,
    /// Seat-rounds where this seat actually played a mix plan other than the search choice.
    pub explored: u64,
    /// Sibling seat-rows written (`2 ×` leaves, both seats, including terminals).
    pub sib_rows: usize,
    /// G×G cells labelled (terminals included).
    pub sib_leaves: usize,
    /// Wall time spent inside sibling resolve + leaf search, summed over games.
    pub sib_secs: f64,
    /// Split of [`Self::sib_secs`]: rules, leaf search, encode, policy setup.
    pub sib_resolve_secs: f64,
    pub sib_search_secs: f64,
    pub sib_encode_secs: f64,
    pub sib_setup_secs: f64,
}

struct Sample {
    dense: [f32; DENSE_LEN],
    ids: [u16; IDS_LEN],
    game_id: u64,
    round: u16,
    seat: u8,
    hand_eval: f32,
    search_value: f32,
    label: f32,
    truncated: u8,
    origin: u8,
    opp_origin: u8,
    package: u8,
    /// bit 0 = this seat explored this round; bit 1 = the other seat did.
    explored: u8,
}

struct PolicySample {
    sample_row: i64,
    decision: i64,
    ids: [u16; POLICY_IDS_LEN],
    dense: [f32; POLICY_DENSE_LEN],
    target: f32,
    /// `score_vs_pass` of this singleton, or NaN when `in_legal` is 0.
    svp: f32,
}

struct GameOut {
    samples: Vec<Sample>,
    truncated: bool,
    decks: [Vec<String>; 2],
    game_id: u64,
    review: GameReview,
    record: Option<Record>,
    policy: Vec<PolicySample>,
    siblings: Vec<crate::bot::siblings::SibSample>,
    sib_roots: Vec<crate::bot::siblings::SibRootRecord>,
    sib_secs: f64,
    sib_leaves: usize,
    sib_timings: crate::bot::siblings::SibGridTimings,
}

struct GameMeta {
    game_id: u64,
    decks: [Vec<String>; 2],
    origins: [String; 2],
    themes: [Option<Vec<String>>; 2],
}

struct ShardBuf {
    samples: Vec<Sample>,
    games: Vec<GameMeta>,
    policy: Vec<PolicySample>,
    next_decision: i64,
    siblings: Vec<crate::bot::siblings::SibSample>,
    sib_roots: Vec<crate::bot::siblings::SibRootRecord>,
}

/// Deterministic id unique for `(seed, game_index)`.
pub fn game_id(seed: u64, g: u64) -> u64 {
    // SplitMix64 of a unique pair; stored so train/val splits by game.
    let mut z = seed
        .wrapping_add(1)
        .wrapping_mul(0x9E37_79B9_7F4A_7C15)
        .wrapping_add(g.wrapping_mul(0xD1B5_4A32_D192_ED03));
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^ (z >> 31)
}

pub fn run(cfg: &DatagenConfig) -> Result<DatagenStats, Box<dyn std::error::Error>> {
    if cfg.layout != LAYOUT_VERSION_V1
        && cfg.layout != LAYOUT_VERSION_V2
        && cfg.layout != LAYOUT_VERSION
    {
        return Err(format!("--layout {}: want 1|2|3", cfg.layout).into());
    }
    if !(0.0..=1.0).contains(&cfg.explore) {
        return Err(format!("--explore {}: want a probability in [0, 1]", cfg.explore).into());
    }
    if !(0.0..=1.0).contains(&cfg.sib_prob) {
        return Err(format!("--sib-prob {}: want a probability in [0, 1]", cfg.sib_prob).into());
    }
    let db = CardDb::load_dir(&cfg.cards)?;
    let vocab = Vocab::from_db(&db);
    let loc_pool = db.default_location_pool();
    let starter = load_starter_decks(&db)?;
    let meta_pool = if cfg.deck_mix.is_some() {
        let dir = resolve_pool_dir(&cfg.deck_pool);
        load_deck_pool(&db, &dir)?
    } else {
        Vec::new()
    };
    let coverage = match &cfg.coverage {
        Some(p) => Some(Coverage::load(p)?),
        None => None,
    };
    let roles: Vec<CardRoles> = (0..db.cards.len() as CardId)
        .map(|id| card_roles(&db, id))
        .collect();
    let net_a = load_net(&cfg.a, &db)?;
    let net_b = load_net(&cfg.b, &db)?;
    let prior = if cfg.deck_info == DeckInfo::Closed {
        let mut p = OppPrior::from_db(&db);
        p.known_decks = starter.iter().map(|d| d.cards.clone()).collect();
        if cfg.deck_mix.is_some() {
            p.known_decks
                .extend(meta_pool.iter().map(|d| d.cards.clone()));
        }
        if let Some(path) = &cfg.prior_file {
            let w = WeightedLists::load(path, &db)?;
            eprintln!(
                "weighted prior {}: {} lists kept, {} skipped (unknown/unsupported cards)",
                path.display(),
                w.kept,
                w.skipped
            );
            p.weighted = Some(Arc::new(w));
        }
        Some(p)
    } else {
        None
    };

    let indices: Vec<u64> = match cfg.only_game {
        Some(i) => vec![i],
        None => (0..cfg.games).collect(),
    };
    let n = indices.len();
    let threads = if cfg.only_game.is_some() {
        1
    } else {
        cfg.threads.max(1)
    };
    let batch = cfg.batch_games.max(1);
    let shard_rows = cfg.shard_rows.max(1);
    let t0 = Instant::now();
    let db = Arc::new(db);
    let vocab = Arc::new(vocab);
    let loc_pool = Arc::new(loc_pool);
    let starter = Arc::new(starter);
    let meta_pool = Arc::new(meta_pool);
    let coverage = Arc::new(coverage);
    let roles = Arc::new(roles);
    let prior = Arc::new(prior);
    let record_set: Arc<HashSet<u64>> = Arc::new(
        record_game_indices(cfg.games, cfg.records)
            .into_iter()
            .collect(),
    );

    std::fs::create_dir_all(&cfg.out)?;
    if cfg.records > 0 {
        std::fs::create_dir_all(cfg.out.join("records"))?;
    }
    let mut buf = ShardBuf {
        samples: Vec::new(),
        games: Vec::new(),
        policy: Vec::new(),
        next_decision: 0,
        siblings: Vec::new(),
        sib_roots: Vec::new(),
    };
    let mut shard_idx = 0usize;
    let mut total_samples = 0usize;
    let mut total_policy_rows = 0usize;
    let mut total_explored = 0u64;
    let mut total_sib_rows = 0usize;
    let mut total_sib_leaves = 0usize;
    let mut total_sib_secs = 0.0f64;
    let mut total_sib_timings = crate::bot::siblings::SibGridTimings::default();
    let mut truncated = 0u64;
    let mut budget_hits = 0u64;
    let mut max_triggers_per_round = 0u32;
    let mut written = 0usize;
    let mut done = 0usize;
    let mut reviews: Vec<GameReview> = Vec::with_capacity(n);

    while done < n {
        let take = (n - done).min(batch);
        let start = done;
        let batch_t = Instant::now();
        let results: Vec<Result<GameOut, String>> = parallel_map(take, threads, {
            let db = db.clone();
            let vocab = vocab.clone();
            let loc_pool = loc_pool.clone();
            let starter = starter.clone();
            let meta_pool = meta_pool.clone();
            let coverage = coverage.clone();
            let roles = roles.clone();
            let prior = prior.clone();
            let net_a = net_a.clone();
            let net_b = net_b.clone();
            let cfg_c = cfg.clone();
            let batch_ids = indices[start..start + take].to_vec();
            let record_set = record_set.clone();
            move |i| {
                let g = batch_ids[i];
                let want_record =
                    cfg_c.records > 0 && (cfg_c.only_game.is_some() || record_set.contains(&g));
                play_one(
                    g,
                    &cfg_c,
                    &db,
                    &vocab,
                    &loc_pool,
                    &starter,
                    &meta_pool,
                    coverage.as_ref().as_ref(),
                    roles.as_ref(),
                    prior.as_ref().as_ref(),
                    net_a.as_ref(),
                    net_b.as_ref(),
                    want_record,
                )
                .map_err(|e| e.to_string())
            }
        });
        for (k, r) in results.into_iter().enumerate() {
            let idx = indices[start + k];
            let g = r.map_err(|e| format!("game {idx}: {e}"))?;
            if g.truncated {
                truncated += 1;
            }
            budget_hits += g.review.budget_hits as u64;
            max_triggers_per_round = max_triggers_per_round.max(g.review.max_triggers_any_round);
            if buf.samples.len() + g.samples.len() > shard_rows && !buf.samples.is_empty() {
                write_shard(
                    &cfg.out,
                    shard_idx,
                    &buf.samples,
                    &buf.games,
                    &buf.policy,
                    &buf.siblings,
                    &buf.sib_roots,
                    &vocab,
                    cfg,
                    &db,
                )?;
                total_policy_rows += buf.policy.len();
                written += 1;
                shard_idx += 1;
                buf.samples.clear();
                buf.games.clear();
                buf.policy.clear();
                buf.next_decision = 0;
                buf.siblings.clear();
                buf.sib_roots.clear();
            }
            total_samples += g.samples.len();
            total_explored += g.samples.iter().filter(|s| s.explored & 1 != 0).count() as u64;
            let sample_base = buf.samples.len() as i64;
            let decision_base = buf.next_decision;
            let mut max_dec = decision_base - 1;
            for mut row in g.policy {
                row.sample_row += sample_base;
                row.decision += decision_base;
                max_dec = max_dec.max(row.decision);
                buf.policy.push(row);
            }
            if max_dec >= buf.next_decision {
                buf.next_decision = max_dec + 1;
            }
            buf.games.push(GameMeta {
                game_id: g.game_id,
                decks: g.decks,
                origins: [
                    origin_label(&g.review.deck_origin[0]),
                    origin_label(&g.review.deck_origin[1]),
                ],
                themes: g.review.themes.clone(),
            });
            buf.samples.extend(g.samples);
            total_sib_rows += g.siblings.len();
            total_sib_leaves += g.sib_leaves;
            total_sib_secs += g.sib_secs;
            total_sib_timings.add(&g.sib_timings);
            buf.siblings.extend(g.siblings);
            buf.sib_roots.extend(g.sib_roots);
            if let Some(rec) = g.record {
                let path = cfg.out.join("records").join(format!("game_{idx}.json"));
                std::fs::write(path, serde_json::to_string_pretty(&rec)?)?;
            }
            reviews.push(g.review);
        }
        done += take;
        let batch_secs = batch_t.elapsed().as_secs_f64().max(1e-9);
        let overall = t0.elapsed().as_secs_f64().max(1e-9);
        let live_shards = written + usize::from(!buf.samples.is_empty());
        eprintln!(
            "datagen {done}/{n} games  batch {:.2} games/s  overall {:.2} games/s  samples {total_samples}  shards {live_shards}",
            take as f64 / batch_secs,
            done as f64 / overall
        );
    }
    if !buf.samples.is_empty() {
        write_shard(
            &cfg.out,
            shard_idx,
            &buf.samples,
            &buf.games,
            &buf.policy,
            &buf.siblings,
            &buf.sib_roots,
            &vocab,
            cfg,
            &db,
        )?;
        total_policy_rows += buf.policy.len();
        written += 1;
    }

    review::write_reports(
        &cfg.out,
        &reviews,
        &db,
        &ReportMeta {
            seed: cfg.seed,
            games: cfg.games,
            a: cfg.a.to_string(),
            b: cfg.b.to_string(),
            decks: decks_arg(cfg),
            max_rounds: cfg.max_rounds,
            min_card_count: cfg.min_card_count,
        },
    )?;

    print_origin_summary(&reviews, &db);

    let gen_secs = t0.elapsed().as_secs_f64().max(1e-9);
    let stats = DatagenStats {
        games: n as u64,
        samples: total_samples,
        truncated,
        budget_hits,
        max_triggers_per_round,
        games_per_s: n as f64 / gen_secs,
        samples_per_s: total_samples as f64 / gen_secs,
        shards: written,
        policy_rows: total_policy_rows,
        explored: total_explored,
        sib_rows: total_sib_rows,
        sib_leaves: total_sib_leaves,
        sib_secs: total_sib_secs,
        sib_resolve_secs: total_sib_timings.resolve_secs,
        sib_search_secs: total_sib_timings.search_secs,
        sib_encode_secs: total_sib_timings.encode_secs,
        sib_setup_secs: total_sib_timings.setup_secs,
    };
    Ok(stats)
}

fn load_net(
    spec: &PolicySpec,
    db: &CardDb,
) -> Result<Option<Arc<ValueNet>>, Box<dyn std::error::Error>> {
    match spec {
        PolicySpec::MatrixNet(p, _) => Ok(Some(Arc::new(ValueNet::load_with_db(p, Some(db))?))),
        _ => Ok(None),
    }
}

fn play_one(
    g: u64,
    cfg: &DatagenConfig,
    db: &CardDb,
    vocab: &Vocab,
    loc_pool: &[u16],
    starter: &[NamedDeck],
    meta_pool: &[NamedDeck],
    coverage: Option<&Coverage>,
    roles: &[CardRoles],
    prior: Option<&OppPrior>,
    net_a: Option<&Arc<ValueNet>>,
    net_b: Option<&Arc<ValueNet>>,
    want_record: bool,
) -> Result<GameOut, Box<dyn std::error::Error>> {
    let gid = game_id(cfg.seed, g);
    let mut rng = Rng::new(gid);
    let picked = pick_decks(
        cfg.decks,
        cfg.deck_mix,
        cfg.same_category,
        db,
        starter,
        meta_pool,
        coverage,
        &mut rng,
    );
    let decks = [picked[0].cards.clone(), picked[1].cards.clone()];
    let origins = [picked[0].origin.clone(), picked[1].origin.clone()];
    let themes = [picked[0].theme.clone(), picked[1].theme.clone()];
    let payoff = [picked[0].payoff.clone(), picked[1].payoff.clone()];
    let enabler = [picked[0].enabler.clone(), picked[1].enabler.clone()];
    let curve_le2 = [picked[0].curve_le2, picked[1].curve_le2];
    let curve_ge7 = [picked[0].curve_ge7, picked[1].curve_ge7];
    let codes = [origin_code(&origins[0]), origin_code(&origins[1])];
    let theme_events = [
        theme_payoff_events(&themes[0]),
        theme_payoff_events(&themes[1]),
    ];
    let deck_names = [ids_to_names(db, &decks[0]), ids_to_names(db, &decks[1])];
    let legendaries = [
        db.card(decks[0][0]).id.clone(),
        db.card(decks[1][0]).id.clone(),
    ];

    let mut pa = build_policy(
        &cfg.a,
        cfg.seed.wrapping_mul(0x9E37_79B9) ^ (g.wrapping_mul(2)),
        cfg.deck_info,
        prior,
        net_a.cloned(),
        cfg.worlds,
        cfg.cands,
    )?;
    let mut pb = build_policy(
        &cfg.b,
        cfg.seed.wrapping_mul(0x7F4A_7C15) ^ (g.wrapping_mul(2).wrapping_add(1)),
        cfg.deck_info,
        prior,
        net_b.cloned(),
        cfg.worlds,
        cfg.cands,
    )?;

    if cfg.only_game.is_some() {
        eprintln!(
            "game {g} gid={gid} p0={:?} p1={:?}",
            deck_names[0], deck_names[1]
        );
    }
    let mut st = crate::game::new_game(
        db,
        &crate::game::Setup {
            decks: [decks[0].clone(), decks[1].clone()],
            location_pool: loc_pool.to_vec(),
            seed: cfg.seed.wrapping_add(g),
        },
    );
    let start_json = if want_record {
        Some(snapshot::save(db, &st))
    } else {
        None
    };
    let r1_priority = st.priority;
    let mut mulligans = [0u8; 2];
    mulligans[0] = pa.mulligan(&st, db, 0, loc_pool);
    mulligans[1] = pb.mulligan(&st, db, 1, loc_pool);
    for p in 0..2 {
        crate::game::mulligan(db, &mut st, p, mulligans[p]);
    }
    let mut samples_raw: Vec<(Obs, u16, u8, f32, u8, f32, u8)> = Vec::new();
    let mut rec_rounds: Vec<[crate::plan::Plan; 2]> = Vec::new();
    let mut plays = Vec::new();
    let mut unspent_mana = Vec::new();
    let mut positions: std::collections::BTreeMap<String, u64> = std::collections::BTreeMap::new();
    let mut policy: Vec<PolicySample> = Vec::new();
    let mut next_decision: i64 = 0;
    // Separate stream so `--explore 0` never draws and stays byte-identical to main.
    let mut explore_rng = if cfg.explore > 0.0 {
        Some(Rng::new(gid ^ EXPLORE_STREAM))
    } else {
        None
    };
    // Independent of game / policy / explore streams. Constructed only when
    // `--siblings` is on, so the off path is byte-identical to today.
    let mut sib_rng = cfg
        .siblings
        .map(|_| Rng::new(gid ^ crate::bot::siblings::SIB_STREAM));
    let mut siblings: Vec<crate::bot::siblings::SibSample> = Vec::new();
    let mut sib_roots: Vec<crate::bot::siblings::SibRootRecord> = Vec::new();
    let mut sib_secs = 0.0f64;
    let mut sib_leaves = 0usize;
    let mut sib_timings = crate::bot::siblings::SibGridTimings::default();
    while st.phase == Phase::Plan && st.round <= cfg.max_rounds {
        count_positions(db, &st, &mut positions);
        // Both seats are encoded from this same `st` before either `plan()`, so
        // a layout-4 join of the two layout-3 rows is the full position.
        let mut pending: Vec<(Obs, u16, u8, f32, u8)> = Vec::with_capacity(2);
        for me in 0..2 {
            let mut obs = Obs::default();
            encode_layout(&st, db, me, vocab, &mut obs, cfg.layout);
            let pkg = package_assembled(&st, me, &theme_events[me], roles);
            pending.push((
                obs,
                st.round as u16,
                me as u8,
                evaluate_weighted(&st, db, me, &cfg.hand_eval.weights()),
                pkg,
            ));
        }
        let a = pa.plan(&st, db, 0, loc_pool);
        let mix_a = pa.last_mix();
        let va = pa.last_value();
        let b = pb.plan(&st, db, 1, loc_pool);
        let mix_b = pb.last_mix();
        let vb = pb.last_value();
        let sv = [va.unwrap_or(f32::NAN), vb.unwrap_or(f32::NAN)];
        let mixes = [mix_a, mix_b];
        let evals = [pa.candidate_eval(), pb.candidate_eval()];
        let mut played = [a, b];
        let mut own_explored = [false, false];
        if let Some(rng) = explore_rng.as_mut() {
            for seat in 0..2 {
                let chosen = std::mem::take(&mut played[seat]);
                let (plan, explored) =
                    maybe_explore(chosen, mixes[seat].as_ref(), cfg.explore, rng);
                played[seat] = plan;
                own_explored[seat] = explored;
            }
        }
        for (i, (obs, round, seat, hand_eval, pkg)) in pending.into_iter().enumerate() {
            let sample_idx = samples_raw.len() as i64;
            let explored = u8::from(own_explored[i]) | (u8::from(own_explored[1 - i]) << 1);
            samples_raw.push((obs, round, seat, hand_eval, pkg, sv[i], explored));
            if cfg.policy_data {
                if let Some((plans, probs)) = &mixes[i] {
                    let rows = collect_policy_rows(&st, db, vocab, i, plans, probs, evals[i]);
                    let decision = next_decision;
                    next_decision += 1;
                    for (_play, ids, dense, target, svp) in rows {
                        policy.push(PolicySample {
                            sample_row: sample_idx,
                            decision,
                            ids,
                            dense,
                            target,
                            svp,
                        });
                    }
                }
            }
        }
        rec_rounds.push([played[0].clone(), played[1].clone()]);
        if let (Some((g0, g1)), Some(rng)) = (cfg.siblings, sib_rng.as_mut()) {
            if bernoulli(rng, cfg.sib_prob) {
                if let (Some((mix0, _)), Some((mix1, _))) = (mixes[0].as_ref(), mixes[1].as_ref()) {
                    let p0 = crate::bot::siblings::pick_sibling_plans(&played[0], mix0, g0, rng);
                    let p1 = crate::bot::siblings::pick_sibling_plans(&played[1], mix1, g1, rng);
                    if let (Some(p0), Some(p1)) = (p0, p1) {
                        let chance_seed = rng.next_u64();
                        let search_seed = crate::bot::siblings::search_seeds(rng);
                        let root_id = crate::bot::siblings::sibling_root_id(gid, st.round as u16);
                        let t_sib = Instant::now();
                        let rows = crate::bot::siblings::generate_sibling_grid(
                            &st,
                            db,
                            vocab,
                            loc_pool,
                            [&p0, &p1],
                            chance_seed,
                            search_seed,
                            cfg.deck_info,
                            prior,
                            [net_a.cloned(), net_b.cloned()],
                            &cfg.sib_search,
                            cfg.hand_eval,
                            gid,
                            st.round as u16,
                            root_id,
                            Some(&mut sib_timings),
                        );
                        sib_secs += t_sib.elapsed().as_secs_f64();
                        sib_leaves += p0.len() * p1.len();
                        sib_roots.push(crate::bot::siblings::SibRootRecord {
                            root_id,
                            game_id: gid,
                            game_index: g,
                            round: st.round as u16,
                            chance_seed,
                            p0,
                            p1,
                        });
                        siblings.extend(rows);
                    }
                }
            }
        }
        let pre_mana = [st.players[0].mana, st.players[1].mana];
        let mut round_plays = [
            played[0]
                .iter()
                .map(|play| review::inspect_play(db, &st, 0, play))
                .collect::<Vec<_>>(),
            played[1]
                .iter()
                .map(|play| review::inspect_play(db, &st, 1, play))
                .collect::<Vec<_>>(),
        ];
        let (accepted, steps) =
            crate::game::resolve_round_steps(db, &mut st, [&played[0], &played[1]]);
        for seat in 0..2 {
            for (i, row) in round_plays[seat].iter_mut().enumerate() {
                row.accepted = i < accepted[seat];
            }
            plays.append(&mut round_plays[seat]);
        }
        unspent_mana.push(review::unspent_from_steps(&steps, pre_mana));
    }
    let truncated = st.outcome.is_none();
    let rounds_played = rec_rounds.len() as u32;
    let samples = samples_raw
        .into_iter()
        .map(
            |(obs, round, seat, hand_eval, package, search_value, explored)| {
                let label = label_for(st.outcome, seat, truncated);
                let origin = codes[seat as usize];
                let opp_origin = codes[1 - seat as usize];
                Sample {
                    dense: {
                        let mut d = [0.0f32; DENSE_LEN];
                        d.copy_from_slice(&obs.dense[..DENSE_LEN]);
                        d
                    },
                    ids: {
                        let mut i = [0u16; IDS_LEN];
                        i.copy_from_slice(&obs.ids[..IDS_LEN]);
                        i
                    },
                    game_id: gid,
                    round,
                    seat,
                    hand_eval,
                    search_value,
                    label,
                    truncated: u8::from(truncated),
                    origin,
                    opp_origin,
                    package,
                    explored,
                }
            },
        )
        .collect();
    let record = start_json.map(|start| Record {
        version: record::VERSION,
        start,
        mulligans,
        rounds: rec_rounds,
        meta: json!({
            "seed": cfg.seed,
            "game": g,
            "decks": deck_names,
            "policies": [cfg.a.to_string(), cfg.b.to_string()],
            "outcome": review::outcome_label(st.outcome, truncated),
            "rounds": rounds_played,
        }),
    });
    let review = GameReview {
        game_index: g,
        rounds_played,
        outcome: st.outcome,
        truncated,
        r1_priority,
        decks: deck_names.clone(),
        deck_origin: origins,
        themes,
        payoff,
        enabler,
        curve_le2,
        curve_ge7,
        positions,
        legendaries,
        mulligans,
        unspent_mana,
        plays,
        budget_hits: st.triggers.hits,
        max_triggers_any_round: st.triggers.max,
    };
    Ok(GameOut {
        samples,
        truncated,
        decks: deck_names,
        game_id: gid,
        review,
        record,
        policy,
        siblings,
        sib_roots,
        sib_secs,
        sib_leaves,
        sib_timings,
    })
}

fn collect_policy_rows(
    st: &crate::state::State,
    db: &CardDb,
    vocab: &Vocab,
    me: usize,
    plans: &[Plan],
    probs: &[f32],
    scorer: Option<(&EvalWeights, Option<&ValueNet>)>,
) -> Vec<(
    Play,
    [u16; POLICY_IDS_LEN],
    [f32; POLICY_DENSE_LEN],
    f32,
    f32,
)> {
    let psum: f32 = probs.iter().copied().sum();
    assert!(
        (psum - 1.0).abs() < 1e-3,
        "mix probabilities sum to {psum}, want ~1"
    );
    let legal = legal_plays(st, db, me, &PlanState::new(st, me));
    let mut plays: Vec<(Play, bool)> = legal.into_iter().map(|p| (p, true)).collect();
    for plan in plans {
        for play in plan {
            if !plays.iter().any(|(q, _)| q == play) {
                plays.push((play.clone(), false));
            }
        }
    }
    plays
        .into_iter()
        .map(|(play, in_legal)| {
            let target: f32 = plans
                .iter()
                .zip(probs.iter())
                .map(|(plan, p)| {
                    if plan.iter().any(|q| q == &play) {
                        *p
                    } else {
                        0.0
                    }
                })
                .sum();
            let (ids, dense) = encode_policy_play(st, db, vocab, me, &play, in_legal);
            let svp = if !in_legal {
                f32::NAN
            } else if let Some((eval, net)) = scorer {
                score_vs_pass(st, db, me, &vec![play.clone()], eval, net)
            } else {
                f32::NAN
            };
            (play, ids, dense, target, svp)
        })
        .collect()
}

/// Independent of deck-pick `Rng::new(gid)` and of the two policy seeds.
const EXPLORE_STREAM: u64 = 0xE827_5B2D_C90E_6F1A;

fn bernoulli(rng: &mut Rng, p: f64) -> bool {
    if p <= 0.0 {
        return false;
    }
    if p >= 1.0 {
        return true;
    }
    let x = rng.next_u64() as f64;
    let thresh = p * 18446744073709551616.0; // 2^64
    x < thresh
}

/// With probability `p`, replace `plan` by a uniform draw from `mix` plans.
/// Skip when there is no mix or only one plan. Drawing the search's own plan
/// is not counted as explored.
fn maybe_explore(
    plan: Plan,
    mix: Option<&(Vec<Plan>, Vec<f32>)>,
    p: f64,
    rng: &mut Rng,
) -> (Plan, bool) {
    let Some((plans, _)) = mix else {
        return (plan, false);
    };
    if plans.len() <= 1 {
        return (plan, false);
    }
    if !bernoulli(rng, p) {
        return (plan, false);
    }
    let pick = plans[rng.below(plans.len())].clone();
    if pick == plan {
        (plan, false)
    } else {
        (pick, true)
    }
}

fn label_for(outcome: Option<Outcome>, seat: u8, truncated: bool) -> f32 {
    if truncated {
        return 0.5;
    }
    match outcome {
        Some(Outcome::Win(p)) if p == seat => 1.0,
        Some(Outcome::Win(_)) => 0.0,
        Some(Outcome::Draw) | None => 0.5,
    }
}

struct PickedDeck {
    cards: Vec<CardId>,
    origin: DeckOrigin,
    theme: Option<Vec<String>>,
    payoff: std::collections::BTreeMap<String, u32>,
    enabler: std::collections::BTreeMap<String, u32>,
    curve_le2: usize,
    curve_ge7: usize,
}

impl PickedDeck {
    fn plain(cards: Vec<CardId>, origin: DeckOrigin) -> Self {
        Self {
            cards,
            origin,
            theme: None,
            payoff: std::collections::BTreeMap::new(),
            enabler: std::collections::BTreeMap::new(),
            curve_le2: 0,
            curve_ge7: 0,
        }
    }
}

fn pick_decks(
    mode: DeckMode,
    mix: Option<DeckMix>,
    same_category: f32,
    db: &CardDb,
    starter: &[NamedDeck],
    meta_pool: &[NamedDeck],
    coverage: Option<&Coverage>,
    rng: &mut Rng,
) -> [PickedDeck; 2] {
    if let Some(mix) = mix {
        let (c0, c1) = mix.sample_pair(same_category, rng);
        return [
            pick_bucket(c0, db, starter, meta_pool, coverage, rng),
            pick_bucket(c1, db, starter, meta_pool, coverage, rng),
        ];
    }
    // Legacy `--decks`: both seats share one coin-flip (byte-identical .npy).
    let use_random = match mode {
        DeckMode::Starter => false,
        DeckMode::Random => true,
        DeckMode::Mix => rng.below(2) == 0,
    };
    if use_random {
        [
            PickedDeck::plain(random_legal_deck(db, rng), DeckOrigin::Random),
            PickedDeck::plain(random_legal_deck(db, rng), DeckOrigin::Random),
        ]
    } else {
        let i0 = rng.below(starter.len());
        let i1 = rng.below(starter.len());
        [
            PickedDeck::plain(
                starter[i0].cards.clone(),
                DeckOrigin::Starter(starter[i0].name.clone()),
            ),
            PickedDeck::plain(
                starter[i1].cards.clone(),
                DeckOrigin::Starter(starter[i1].name.clone()),
            ),
        ]
    }
}

fn pick_bucket(
    bucket: MixBucket,
    db: &CardDb,
    starter: &[NamedDeck],
    meta_pool: &[NamedDeck],
    coverage: Option<&Coverage>,
    rng: &mut Rng,
) -> PickedDeck {
    match bucket {
        MixBucket::Meta => {
            let i = rng.below(meta_pool.len());
            PickedDeck::plain(
                meta_pool[i].cards.clone(),
                DeckOrigin::Meta(meta_pool[i].file.clone()),
            )
        }
        MixBucket::Themed => {
            let t = themed_deck(db, rng, coverage);
            PickedDeck {
                cards: t.deck,
                origin: DeckOrigin::Themed(t.legendary.clone()),
                theme: Some(t.theme),
                payoff: t.payoff,
                enabler: t.enabler,
                curve_le2: t.curve_le2,
                curve_ge7: t.curve_ge7,
            }
        }
        MixBucket::Random => {
            PickedDeck::plain(playable_random_deck(db, rng, coverage), DeckOrigin::Random)
        }
        MixBucket::Starter => {
            let i = rng.below(starter.len());
            PickedDeck::plain(
                starter[i].cards.clone(),
                DeckOrigin::Starter(starter[i].name.clone()),
            )
        }
    }
}

pub fn random_legal_deck(db: &CardDb, rng: &mut Rng) -> Vec<CardId> {
    let legs: Vec<CardId> = (0..db.cards.len() as CardId)
        .filter(|&id| {
            let c = db.card(id);
            c.legendary && c.unsupported().is_none()
        })
        .collect();
    let mut pool: Vec<CardId> = (0..db.cards.len() as CardId)
        .filter(|&id| {
            let c = db.card(id);
            !c.token && !c.legendary && c.unsupported().is_none()
        })
        .collect();
    let leg = legs[rng.below(legs.len())];
    let mut picks = Vec::with_capacity(12);
    while picks.len() < 12 && !pool.is_empty() {
        let i = rng.below(pool.len());
        picks.push(pool.swap_remove(i));
    }
    let mut deck = vec![leg];
    for id in picks {
        deck.push(id);
        deck.push(id);
    }
    deck
}

fn ids_to_names(db: &CardDb, ids: &[CardId]) -> Vec<String> {
    ids.iter().map(|&id| db.card(id).id.clone()).collect()
}

fn write_shard(
    dir: &Path,
    idx: usize,
    samples: &[Sample],
    games: &[GameMeta],
    policy: &[PolicySample],
    siblings: &[crate::bot::siblings::SibSample],
    sib_roots: &[crate::bot::siblings::SibRootRecord],
    vocab: &Vocab,
    cfg: &DatagenConfig,
    db: &CardDb,
) -> Result<(), Box<dyn std::error::Error>> {
    let shard = dir.join(format!("{idx:06}"));
    std::fs::create_dir_all(&shard)?;
    let n = samples.len();
    let dense_len = dense_len_for(cfg.layout);
    let ids_len = ids_len_for(cfg.layout);
    let mut dense = Vec::with_capacity(n * dense_len);
    let mut ids = Vec::with_capacity(n * ids_len);
    let mut game_id = Vec::with_capacity(n);
    let mut round = Vec::with_capacity(n);
    let mut seat = Vec::with_capacity(n);
    let mut label = Vec::with_capacity(n);
    let mut hand_eval = Vec::with_capacity(n);
    let mut search_value = Vec::with_capacity(n);
    let mut truncated = Vec::with_capacity(n);
    let mut origin = Vec::with_capacity(n);
    let mut opp_origin = Vec::with_capacity(n);
    let mut package = Vec::with_capacity(n);
    let mut explored = Vec::with_capacity(n);
    for s in samples {
        dense.extend_from_slice(&s.dense[..dense_len]);
        ids.extend_from_slice(&s.ids[..ids_len]);
        game_id.push(s.game_id);
        round.push(s.round);
        seat.push(s.seat);
        label.push(s.label);
        hand_eval.push(s.hand_eval);
        search_value.push(s.search_value);
        truncated.push(s.truncated);
        origin.push(s.origin);
        opp_origin.push(s.opp_origin);
        package.push(s.package);
        explored.push(s.explored);
    }
    npy::write_f32_2d(shard.join("dense.npy"), n, dense_len, &dense)?;
    npy::write_u16_2d(shard.join("ids.npy"), n, ids_len, &ids)?;
    let v2 = cfg.layout != LAYOUT_VERSION_V1;
    let feat_meta = if v2 {
        let (feat_layout, card_feat, loc_feat) =
            crate::bot::features::vocab_feature_matrices(db, vocab);
        npy::write_f32_2d(
            shard.join("card_features.npy"),
            vocab.len(),
            feat_layout.f_card(),
            &card_feat,
        )?;
        npy::write_f32_2d(
            shard.join("loc_features.npy"),
            vocab.len(),
            feat_layout.f_loc(),
            &loc_feat,
        )?;
        Some(json!({
            "card": feat_layout.card_names,
            "loc": feat_layout.loc_names,
        }))
    } else {
        None
    };
    npy::write_u64_1d(shard.join("game_id.npy"), &game_id)?;
    npy::write_u16_1d(shard.join("round.npy"), &round)?;
    npy::write_u8_1d(shard.join("seat.npy"), &seat)?;
    npy::write_f32_1d(shard.join("label.npy"), &label)?;
    npy::write_f32_1d(shard.join("hand_eval.npy"), &hand_eval)?;
    npy::write_f32_1d(shard.join("search_value.npy"), &search_value)?;
    npy::write_u8_1d(shard.join("truncated.npy"), &truncated)?;
    npy::write_u8_1d(shard.join("deck_origin.npy"), &origin)?;
    npy::write_u8_1d(shard.join("opp_origin.npy"), &opp_origin)?;
    npy::write_u8_1d(shard.join("package_assembled.npy"), &package)?;
    npy::write_u8_1d(shard.join("explored.npy"), &explored)?;

    let decks: Vec<serde_json::Value> = games
        .iter()
        .map(|g| {
            let mut obj = json!({
                "game_id": g.game_id,
                "p0": g.decks[0],
                "p1": g.decks[1],
                "p0_origin": g.origins[0],
                "p1_origin": g.origins[1],
            });
            if let Some(t) = &g.themes[0] {
                obj["p0_theme"] = json!(t);
            }
            if let Some(t) = &g.themes[1] {
                obj["p1_theme"] = json!(t);
            }
            obj
        })
        .collect();
    let mut meta = json!({
        "encoding": layout_json_for(cfg.layout),
        "vocab": vocab.strings,
        "args": {
            "games": cfg.games,
            "threads": cfg.threads,
            "seed": cfg.seed,
            "a": cfg.a.to_string(),
            "b": cfg.b.to_string(),
            "worlds": cfg.worlds,
            "cands": cfg.cands,
            "decks": decks_arg(cfg),
            "layout": cfg.layout,
            "deck_info": match cfg.deck_info {
                DeckInfo::Open => "open",
                DeckInfo::Closed => "closed",
            },
            "max_rounds": cfg.max_rounds,
            "hand_eval": cfg.hand_eval.as_str(),
            "explore": cfg.explore,
        },
        "rows": n,
        "games_in_shard": games.len(),
        "decks": decks,
        "eval": cfg.hand_eval.as_str(),
    });
    if let Some(features) = feat_meta {
        meta["features"] = features;
    }
    if cfg.policy_data {
        let m = policy.len();
        let mut policy_row = Vec::with_capacity(m);
        let mut policy_ids = Vec::with_capacity(m * POLICY_IDS_LEN);
        let mut policy_dense = Vec::with_capacity(m * POLICY_DENSE_LEN);
        let mut policy_target = Vec::with_capacity(m);
        let mut policy_decision = Vec::with_capacity(m);
        let mut policy_svp = Vec::with_capacity(m);
        for r in policy {
            policy_row.push(r.sample_row);
            policy_ids.extend_from_slice(&r.ids);
            policy_dense.extend_from_slice(&r.dense);
            policy_target.push(r.target);
            policy_decision.push(r.decision);
            policy_svp.push(r.svp);
        }
        npy::write_i64_1d(shard.join("policy_row.npy"), &policy_row)?;
        npy::write_u16_2d(shard.join("policy_ids.npy"), m, POLICY_IDS_LEN, &policy_ids)?;
        npy::write_f32_2d(
            shard.join("policy_dense.npy"),
            m,
            POLICY_DENSE_LEN,
            &policy_dense,
        )?;
        npy::write_f32_1d(shard.join("policy_target.npy"), &policy_target)?;
        npy::write_i64_1d(shard.join("policy_decision.npy"), &policy_decision)?;
        npy::write_f32_1d(shard.join("policy_svp.npy"), &policy_svp)?;
        meta["policy"] = json!({
            "dense_len": POLICY_DENSE_LEN,
            "ids_len": POLICY_IDS_LEN,
            "dense_fields": POLICY_DENSE_FIELDS,
            "ids_fields": POLICY_IDS_FIELDS,
            "svp": "policy_svp.npy",
        });
    }
    if cfg.siblings.is_some() {
        write_sib_files(&shard, siblings, sib_roots, cfg)?;
        meta["siblings"] = json!({
            "grid": format!("{}x{}", cfg.siblings.unwrap().0, cfg.siblings.unwrap().1),
            "prob": cfg.sib_prob,
            "search": cfg.sib_search.to_string(),
            "rows": siblings.len(),
            "roots": sib_roots.len(),
            "layout": LAYOUT_VERSION,
        });
    }
    std::fs::write(
        shard.join("shard.json"),
        serde_json::to_string_pretty(&meta)?,
    )?;
    Ok(())
}

fn write_sib_files(
    shard: &Path,
    siblings: &[crate::bot::siblings::SibSample],
    sib_roots: &[crate::bot::siblings::SibRootRecord],
    _cfg: &DatagenConfig,
) -> Result<(), Box<dyn std::error::Error>> {
    let n = siblings.len();
    let mut dense = Vec::with_capacity(n * DENSE_LEN);
    let mut ids = Vec::with_capacity(n * IDS_LEN);
    let mut target = Vec::with_capacity(n);
    let mut value = Vec::with_capacity(n);
    let mut value_opp = Vec::with_capacity(n);
    let mut game_id = Vec::with_capacity(n);
    let mut round = Vec::with_capacity(n);
    let mut seat = Vec::with_capacity(n);
    let mut root = Vec::with_capacity(n);
    let mut own_plan = Vec::with_capacity(n);
    let mut opp_plan = Vec::with_capacity(n);
    let mut terminal = Vec::with_capacity(n);
    let mut hand_eval = Vec::with_capacity(n);
    let mut chance = Vec::with_capacity(n);
    for s in siblings {
        dense.extend_from_slice(&s.dense);
        ids.extend_from_slice(&s.ids);
        target.push(s.target);
        value.push(s.value);
        value_opp.push(s.value_opp);
        game_id.push(s.game_id);
        round.push(s.round);
        seat.push(s.seat);
        root.push(s.root_id);
        own_plan.push(s.own_plan);
        opp_plan.push(s.opp_plan);
        terminal.push(s.terminal);
        hand_eval.push(s.hand_eval);
        chance.push(s.chance_seed);
    }
    npy::write_f32_2d(shard.join("sib_dense.npy"), n, DENSE_LEN, &dense)?;
    npy::write_u16_2d(shard.join("sib_ids.npy"), n, IDS_LEN, &ids)?;
    npy::write_f32_1d(shard.join("sib_target.npy"), &target)?;
    npy::write_f32_1d(shard.join("sib_value.npy"), &value)?;
    npy::write_f32_1d(shard.join("sib_value_opp.npy"), &value_opp)?;
    npy::write_u64_1d(shard.join("sib_game_id.npy"), &game_id)?;
    npy::write_u16_1d(shard.join("sib_round.npy"), &round)?;
    npy::write_u8_1d(shard.join("sib_seat.npy"), &seat)?;
    npy::write_u64_1d(shard.join("sib_root.npy"), &root)?;
    npy::write_u8_1d(shard.join("sib_own_plan.npy"), &own_plan)?;
    npy::write_u8_1d(shard.join("sib_opp_plan.npy"), &opp_plan)?;
    npy::write_u8_1d(shard.join("sib_terminal.npy"), &terminal)?;
    npy::write_f32_1d(shard.join("sib_hand_eval.npy"), &hand_eval)?;
    npy::write_u64_1d(shard.join("sib_chance.npy"), &chance)?;
    std::fs::write(
        shard.join("sib_roots.json"),
        serde_json::to_string(&sib_roots)?,
    )?;
    Ok(())
}

fn print_origin_summary(reviews: &[GameReview], _db: &CardDb) {
    let mut counts = std::collections::BTreeMap::<&'static str, u64>::new();
    let mut pairs = std::collections::BTreeMap::<String, u64>::new();
    let mut themed_examples: Vec<(
        String,
        Vec<String>,
        std::collections::BTreeMap<String, u32>,
        std::collections::BTreeMap<String, u32>,
        usize,
        usize,
        Vec<String>,
    )> = Vec::new();
    for g in reviews {
        *pairs
            .entry(format!(
                "{}-{}",
                origin_kind(&g.deck_origin[0]),
                origin_kind(&g.deck_origin[1])
            ))
            .or_insert(0) += 1;
        for seat in 0..2 {
            *counts.entry(origin_kind(&g.deck_origin[seat])).or_insert(0) += 1;
            if themed_examples.len() < 3 {
                if let (DeckOrigin::Themed(leg), Some(theme)) =
                    (&g.deck_origin[seat], &g.themes[seat])
                {
                    let mut names = g.decks[seat].clone();
                    names.sort();
                    names.dedup();
                    names.retain(|id| id != leg);
                    themed_examples.push((
                        leg.clone(),
                        theme.clone(),
                        g.payoff[seat].clone(),
                        g.enabler[seat].clone(),
                        g.curve_le2[seat],
                        g.curve_ge7[seat],
                        names,
                    ));
                }
            }
        }
    }
    let total: u64 = counts.values().sum();
    let mut parts: Vec<String> = Vec::new();
    for key in ["meta", "themed", "random", "starter"] {
        let n = counts.get(key).copied().unwrap_or(0);
        let pct = if total == 0 {
            0.0
        } else {
            100.0 * n as f64 / total as f64
        };
        parts.push(format!("{key}={n} ({pct:.1}%)"));
    }
    eprintln!("deck-origin counts ({total} seats): {}", parts.join("  "));
    let games = reviews.len() as u64;
    let mut pair_parts: Vec<String> = Vec::new();
    for (k, n) in &pairs {
        let pct = if games == 0 {
            0.0
        } else {
            100.0 * *n as f64 / games as f64
        };
        pair_parts.push(format!("{k}={n} ({pct:.1}%)"));
    }
    eprintln!("category pairs ({games} games): {}", pair_parts.join("  "));
    for (i, (leg, theme, payoff, enabler, le2, ge7, cards)) in themed_examples.iter().enumerate() {
        eprintln!(
            "themed example {}: {leg}  theme={}  payoffs={}  enablers={}  curve=≤2:{le2} ≥7:{ge7}  cards={}",
            i + 1,
            theme.join(","),
            fmt_counts(payoff),
            fmt_counts(enabler),
            cards.join(",")
        );
    }
}

fn fmt_counts(m: &std::collections::BTreeMap<String, u32>) -> String {
    if m.is_empty() {
        return "-".into();
    }
    m.iter()
        .map(|(k, v)| format!("{k}:{v}"))
        .collect::<Vec<_>>()
        .join(",")
}

fn theme_payoff_events(theme: &Option<Vec<String>>) -> std::collections::BTreeSet<String> {
    theme
        .as_ref()
        .map(|t| {
            t.iter()
                .filter(|s| decks::is_payoff_event(s))
                .cloned()
                .collect()
        })
        .unwrap_or_default()
}

fn package_assembled(
    st: &crate::state::State,
    me: usize,
    events: &std::collections::BTreeSet<String>,
    roles: &[CardRoles],
) -> u8 {
    if events.is_empty() {
        return 0;
    }
    let mut pay = std::collections::BTreeSet::new();
    let mut en = std::collections::BTreeSet::new();
    let mut consider = |id: CardId| {
        let r = &roles[id as usize];
        if r.payoffs.intersection(events).next().is_some() {
            pay.insert(id);
        }
        if r.enablers.intersection(events).next().is_some() {
            en.insert(id);
        }
    };
    for h in &st.players[me].hand {
        consider(h.card);
    }
    for loc in 0..crate::state::LOCATIONS {
        for sp in 0..crate::state::SPACES {
            if let Some(u) = &st.board[me][loc][sp] {
                consider(u.card);
            }
        }
    }
    for &id in &st.players[me].graveyard {
        consider(id);
    }
    u8::from(pay.len() >= 2 && en.len() >= 2)
}

fn count_positions(
    db: &CardDb,
    st: &crate::state::State,
    out: &mut std::collections::BTreeMap<String, u64>,
) {
    for p in 0..2 {
        for h in &st.players[p].hand {
            *out.entry(db.card(h.card).id.clone()).or_insert(0) += 1;
        }
        for loc in 0..crate::state::LOCATIONS {
            for sp in 0..crate::state::SPACES {
                if let Some(u) = &st.board[p][loc][sp] {
                    *out.entry(db.card(u.card).id.clone()).or_insert(0) += 1;
                }
            }
        }
    }
}

#[cfg(test)]
mod policy_row_tests {
    use super::*;
    use crate::bot::matrix::MatrixPolicy;
    use crate::bot::Policy;
    use crate::game::{self, Setup};

    fn opening() -> (CardDb, crate::state::State, Vec<u16>) {
        let dir = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../cards/sets");
        let db = CardDb::load_dir(&dir).unwrap();
        let load_deck = |db: &CardDb, f: &str| {
            let p = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
                .join("../decks")
                .join(f);
            db.deck(&serde_json::from_str(&std::fs::read_to_string(p).unwrap()).unwrap())
                .unwrap()
        };
        let pigs = load_deck(&db, "three-pigs.json");
        let arthur = load_deck(&db, "king-arthur.json");
        let pool = db.supported_locations();
        let mut st = game::new_game(
            &db,
            &Setup {
                decks: [pigs, arthur],
                location_pool: pool.clone(),
                seed: 1,
            },
        );
        game::mulligan(&db, &mut st, 0, 0);
        game::mulligan(&db, &mut st, 1, 0);
        (db, st, pool)
    }

    #[test]
    fn policy_rows_cover_mix_plays_and_match_recomputed_targets() {
        let (db, st, pool) = opening();
        let vocab = Vocab::from_db(&db);
        let mut bot = MatrixPolicy::new(1);
        bot.worlds = 2;
        bot.cands = 6;
        bot.iters = 200;
        bot.deterministic = true;
        let _ = bot.plan(&st, &db, 0, &pool);
        let (plans, probs) = bot.last_mix().expect("matrix stores last_mix");
        let psum: f32 = probs.iter().sum();
        assert!((psum - 1.0).abs() < 1e-3, "psum={psum}");
        let rows = collect_policy_rows(&st, &db, &vocab, 0, &plans, &probs, bot.candidate_eval());
        assert!(!rows.is_empty());
        for plan in &plans {
            for play in plan {
                assert!(
                    rows.iter().any(|(p, _, _, _, _)| p == play),
                    "mix play {play:?} missing a policy row"
                );
            }
        }
        let mut max_t = f32::NEG_INFINITY;
        for (play, _, dense, target, svp) in &rows {
            assert!(
                *target >= 0.0 && *target <= 1.0 + 1e-5,
                "target {target} out of [0,1]"
            );
            let recomputed: f32 = plans
                .iter()
                .zip(probs.iter())
                .map(|(plan, p)| {
                    if plan.iter().any(|q| q == play) {
                        *p
                    } else {
                        0.0
                    }
                })
                .sum();
            assert!(
                (target - recomputed).abs() < 1e-5,
                "target {target} != recomputed {recomputed} for {play:?}"
            );
            max_t = max_t.max(*target);
            let in_legal = dense[21] > 0.5;
            if !in_legal {
                assert!(svp.is_nan(), "in_legal=0 must be NaN svp, got {svp}");
            } else {
                assert!(svp.is_finite(), "in_legal=1 svp must be finite, got {svp}");
                let recomputed =
                    score_vs_pass(&st, &db, 0, &vec![play.clone()], &bot.weights, None);
                assert!(
                    (svp - recomputed).abs() < 1e-5,
                    "svp {svp} != score_vs_pass {recomputed} for {play:?}"
                );
            }
        }
        let expected_max = rows
            .iter()
            .map(|(play, _, _, _, _)| {
                plans
                    .iter()
                    .zip(probs.iter())
                    .map(|(plan, p)| {
                        if plan.iter().any(|q| q == play) {
                            *p
                        } else {
                            0.0
                        }
                    })
                    .sum::<f32>()
            })
            .fold(f32::NEG_INFINITY, f32::max);
        assert!((max_t - expected_max).abs() < 1e-5);
    }
}
