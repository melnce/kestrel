//! Bit-identity of inline vs native-parallel pair scoring, world transfer, sabotage.

use std::sync::Arc;

use kestrel_engine::bot::{
    decode_complete, decode_jobs, decode_worlds, encode_complete, encode_jobs, encode_worlds,
    inline_scorer, play_game, DeckInfo, EvalWeights, MatrixOptions, MatrixPolicy, PairScorer,
    Policy, RandomPolicy, ScoreJob, SwapScorer, ThreadScorer, ValueNet,
};
use kestrel_engine::db::{CardDb, CardId, LocId};
use kestrel_engine::game::{self, Setup};
use kestrel_engine::plan::Plan;
use kestrel_engine::state::{HandCard, State, TriggerBook};

fn load() -> (CardDb, [Vec<CardId>; 2], Vec<LocId>) {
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
    (db, [pigs, arthur], pool)
}

fn bundled_net(db: &CardDb) -> Arc<ValueNet> {
    let p = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../wasm/nets/strongest.json");
    Arc::new(ValueNet::load_with_db(&p, Some(db)).expect("bundled strongest.json"))
}

#[derive(Clone, Debug, PartialEq)]
struct Decision {
    plan: Plan,
    mix: Vec<Plan>,
    p_bits: Vec<u32>,
    v_bits: u32,
    rng: u64,
}

fn collect(
    db: &CardDb,
    decks: [Vec<CardId>; 2],
    pool: &[LocId],
    opts: &str,
    net: Arc<ValueNet>,
    scorer: Option<Arc<dyn PairScorer>>,
    search_threads: usize,
    want: usize,
) -> Vec<Decision> {
    collect_info(
        db,
        decks,
        pool,
        opts,
        net,
        scorer,
        search_threads,
        want,
        DeckInfo::Closed,
    )
}

fn collect_info(
    db: &CardDb,
    decks: [Vec<CardId>; 2],
    pool: &[LocId],
    opts: &str,
    net: Arc<ValueNet>,
    scorer: Option<Arc<dyn PairScorer>>,
    search_threads: usize,
    want: usize,
    deck_info: DeckInfo,
) -> Vec<Decision> {
    let parsed = MatrixOptions::parse(opts).unwrap();
    let mut out = Vec::new();
    let mut game = 1u64;
    while out.len() < want {
        struct Rec<'a> {
            inner: &'a mut MatrixPolicy,
            out: &'a mut Vec<Decision>,
            want: usize,
        }
        impl Policy for Rec<'_> {
            fn name(&self) -> String {
                self.inner.name()
            }
            fn mulligan(&mut self, st: &State, db: &CardDb, me: usize, loc_pool: &[LocId]) -> u8 {
                self.inner.mulligan(st, db, me, loc_pool)
            }
            fn plan(&mut self, st: &State, db: &CardDb, me: usize, loc_pool: &[LocId]) -> Plan {
                let p = self.inner.plan(st, db, me, loc_pool);
                if self.out.len() < self.want {
                    let (mix, weights) = self.inner.last_mix().expect("mix");
                    let v = self.inner.last_value().expect("value");
                    self.out.push(Decision {
                        plan: p.clone(),
                        mix,
                        p_bits: weights.iter().map(|x| x.to_bits()).collect(),
                        v_bits: v.to_bits(),
                        rng: self.inner.rng_state(),
                    });
                }
                p
            }
        }
        let mut m = MatrixPolicy::new(10_000 + game);
        m.deterministic = true;
        m.deck_info = deck_info;
        m.apply_options(&parsed);
        m.value = Some(net.clone());
        m.search_threads = search_threads.max(1);
        if let Some(s) = &scorer {
            m.set_scorer(s.clone());
        }
        let mut rec = Rec {
            inner: &mut m,
            out: &mut out,
            want,
        };
        let mut rand = RandomPolicy::new(20_000 + game);
        let _ = play_game(
            db,
            decks.clone(),
            pool,
            400 + game,
            12,
            [&mut rec, &mut rand],
        );
        game += 1;
        if game > 80 {
            break;
        }
    }
    assert!(
        out.len() >= want,
        "only collected {} / {want} decisions",
        out.len()
    );
    out.truncate(want);
    out
}

fn assert_same(label: &str, a: &[Decision], b: &[Decision]) {
    assert_eq!(a.len(), b.len(), "{label} len");
    for (i, (x, y)) in a.iter().zip(b.iter()).enumerate() {
        assert_eq!(x, y, "{label} decision {i}");
    }
}

#[test]
fn parallel_search_bit_identical_to_inline() {
    let (db, decks, pool) = load();
    let net = bundled_net(&db);
    let small = "oracle=2,worlds=4,cands=16,anchors=8,mutate=8";
    let sandbox = "oracle=2,worlds=8,cands=32,anchors=16,mutate=8";
    for (opts, n) in [(small, 30usize), (sandbox, 30)] {
        let inline = collect(&db, decks.clone(), &pool, opts, net.clone(), None, 1, n);
        for threads in [1usize, 3, 8] {
            let par = collect(
                &db,
                decks.clone(),
                &pool,
                opts,
                net.clone(),
                Some(Arc::new(ThreadScorer::new(threads))),
                threads,
                n,
            );
            assert_same(&format!("{opts} threads={threads}"), &inline, &par);
        }
    }
}

#[test]
fn swap_two_batch_results_breaks_identity() {
    let (db, decks, pool) = load();
    let net = bundled_net(&db);
    let opts = "oracle=2,worlds=4,cands=16,anchors=8,mutate=8";
    let inline = collect(&db, decks.clone(), &pool, opts, net.clone(), None, 1, 4);
    let sab = Arc::new(SwapScorer {
        inner: inline_scorer(),
        i: 0,
        j: 1,
    }) as Arc<dyn PairScorer>;
    let swapped = collect(&db, decks, &pool, opts, net, Some(sab), 1, 4);
    assert_ne!(
        inline, swapped,
        "swapping two batch results must change plan/mix/value/rng"
    );
}

#[test]
fn complete_world_round_trips_skipped_serde_fields() {
    let (db, decks, pool) = load();
    let mut st = game::new_game(
        &db,
        &Setup {
            decks,
            location_pool: pool,
            seed: 7,
        },
    );
    game::mulligan(&db, &mut st, 0, 0);
    game::mulligan(&db, &mut st, 1, 0);
    let uid = st.players[0].hand[0].uid;
    let card = st.players[0].hand[0].card;
    st.note_known_hand(0, uid, card);
    st.note_known_deck(1, card, 2);
    st.hand_deltas.push((uid, 1, -2));
    if let Some(h) = st.players[0].hand.first_mut() {
        h.muted = true;
        h.cost_delta = 3;
    }
    if let Some(u) = st.board[0][0][0].as_mut() {
        u.muted = true;
        u.eor_power = 2;
    }
    st.triggers = TriggerBook {
        remaining: 42,
        hits: 3,
        fired: 5,
        max: 7,
    };
    st.revealing = Some(uid);
    let aside_uid = st.alloc_uid();
    st.planned_aside[0].push(HandCard {
        uid: aside_uid,
        card,
        cost_delta: -1,
        temporary: true,
        discard_before_combat: Some(2),
        muted: true,
        paid_cost: 0,
    });
    st.occupy_face_down(1, 2, 1, aside_uid, 3);
    st.gy_muted[0] = vec![true];
    st.deck_muted[1] = vec![false, true];
    st.deck_delta[0] = vec![(1, 1)];
    st.gy_delta[1] = vec![(-1, 2)];

    let bytes = encode_complete(&st);
    let back = decode_complete(&bytes).expect("decode");
    assert_eq!(back.known_hand, st.known_hand);
    assert_eq!(back.known_deck, st.known_deck);
    assert_eq!(back.hand_deltas, st.hand_deltas);
    assert_eq!(back.gy_delta, st.gy_delta);
    assert_eq!(back.gy_muted, st.gy_muted);
    assert_eq!(back.deck_delta, st.deck_delta);
    assert_eq!(back.deck_muted, st.deck_muted);
    assert_eq!(back.triggers.remaining, st.triggers.remaining);
    assert_eq!(back.triggers.hits, st.triggers.hits);
    assert_eq!(back.triggers.fired, st.triggers.fired);
    assert_eq!(back.triggers.max, st.triggers.max);
    assert_eq!(back.revealing, st.revealing);
    assert_eq!(back.planned_aside, st.planned_aside);
    assert_eq!(back.face_down_hand, st.face_down_hand);
    assert_eq!(back.face_down_seq, st.face_down_seq);
    assert_eq!(back.players[0].hand[0].muted, true);
    assert_eq!(back, st);

    let snap = serde_json::to_vec(&st).unwrap();
    let via_snap: State = serde_json::from_slice(&snap).unwrap();
    assert!(
        via_snap.known_hand.iter().all(|v| v.is_empty()),
        "snapshot serde must still skip known_hand"
    );
    assert!(via_snap.known_deck.iter().all(|v| v.is_empty()));
    assert_eq!(via_snap.triggers.remaining, 10_000);
    assert!(via_snap.revealing.is_none());
    assert!(via_snap.planned_aside.iter().all(|v| v.is_empty()));
    assert_eq!(
        via_snap.face_down_hand, [[[0; 3]; 3]; 2],
        "snapshot serde must still skip face_down_hand"
    );
    assert_eq!(via_snap.face_down_seq, [[[0; 3]; 3]; 2]);
}

#[test]
fn jobs_blob_round_trips_interned_plans() {
    let pass: Plan = Vec::new();
    let jobs = [
        ScoreJob {
            world: 0,
            mine: &pass,
            theirs: &pass,
        },
        ScoreJob {
            world: 1,
            mine: &pass,
            theirs: &pass,
        },
    ];
    let bytes = encode_jobs(&jobs, 0);
    let blob = decode_jobs(&bytes).expect("jobs");
    assert_eq!(blob.decision_id, 0);
    assert_eq!(blob.plans.len(), 1, "interned by pointer");
    assert_eq!(blob.jobs, vec![(0, 0, 0), (1, 0, 0)]);
}

/// Run alone: `KESTREL_MATRIX_LOG=1 cargo test --release -p kestrel-engine --test search_par -- --ignored --nocapture log_serial_share`
#[test]
#[ignore]
fn log_serial_share_large_opts() {
    std::env::set_var("KESTREL_MATRIX_LOG", "1");
    let (db, decks, pool) = load();
    let net = bundled_net(&db);
    let large = "oracle=2,worlds=16,cands=64,anchors=32,mutate=8";
    let _ = collect(&db, decks, &pool, large, net, None, 1, 4);
}

#[test]
fn encode_worlds_preserves_me_and_net_flag() {
    let (db, decks, pool) = load();
    let st = game::new_game(
        &db,
        &Setup {
            decks,
            location_pool: pool,
            seed: 3,
        },
    );
    let wts = EvalWeights::default();
    let bytes = encode_worlds(&[st.clone()], 1, &wts, true, 42);
    let blob = decode_worlds(&bytes).unwrap();
    assert_eq!(blob.decision_id, 42);
    assert_eq!(blob.me, 1);
    assert!(blob.use_net);
    assert_eq!(blob.worlds.len(), 1);
    assert_eq!(blob.worlds[0], st);
}

/// What a browser helper does: encode the batch, decode it, score the decoded plans.
struct WireScorer(std::sync::Mutex<(u32, usize)>);

impl PairScorer for WireScorer {
    fn score_pairs(
        &self,
        ctx: &kestrel_engine::bot::ScoreCtx<'_>,
        jobs: &[ScoreJob<'_>],
    ) -> Vec<f32> {
        let mut g = self.0.lock().unwrap();
        let blob = decode_jobs(&encode_jobs(jobs, 0)).unwrap();
        for (j, &(_, a, b)) in jobs.iter().zip(&blob.jobs) {
            g.0 += 1;
            if blob.plans[a] != *j.mine || blob.plans[b] != *j.theirs {
                g.1 += 1;
            }
        }
        let owned: Vec<ScoreJob> = blob
            .jobs
            .iter()
            .map(|&(world, a, b)| ScoreJob {
                world,
                mine: &blob.plans[a],
                theirs: &blob.plans[b],
            })
            .collect();
        kestrel_engine::bot::score_jobs_inline(ctx, &owned)
    }
}

#[test]
fn wire_round_trip_scores_the_same_plans() {
    let (db, decks, pool) = load();
    let net = bundled_net(&db);
    let opts = "oracle=2,worlds=8,cands=32,anchors=16,mutate=8";
    let inline = collect(&db, decks.clone(), &pool, opts, net.clone(), None, 1, 20);
    let wire = Arc::new(WireScorer(std::sync::Mutex::new((0, 0))));
    let got = collect(&db, decks, &pool, opts, net, Some(wire.clone()), 1, 20);
    let g = wire.0.lock().unwrap();
    let diff = inline.iter().zip(&got).filter(|(a, b)| a != b).count();
    eprintln!(
        "jobs {} wrong plans {} decisions differing {}",
        g.0, g.1, diff
    );
    assert_eq!(g.1, 0, "decoded plan differs from the live plan");
    assert_same("wire", &inline, &got);
}

#[test]
fn oppm_zero_bit_identical_to_absent() {
    let (db, decks, pool) = load();
    let net = bundled_net(&db);
    let a = "oracle=2,worlds=4,cands=16,anchors=8,mutate=8,top2=5,top2w=3";
    let b = "oracle=2,worlds=4,cands=16,anchors=8,mutate=8,top2=5,top2w=3,oppm=0";
    let da = collect(&db, decks.clone(), &pool, a, net.clone(), None, 1, 12);
    let dbits = collect(&db, decks, &pool, b, net, None, 1, 12);
    assert_same("oppm=0 vs omitted", &da, &dbits);
}

#[test]
fn omown_zero_bit_identical_to_absent() {
    let (db, decks, pool) = load();
    let net = bundled_net(&db);
    let a = "oracle=1,worlds=2,cands=8,anchors=4,mutate=2,oppm=60,oppw=1,oppc=4";
    let b = "oracle=1,worlds=2,cands=8,anchors=4,mutate=2,oppm=60,oppw=1,oppc=4,omown=0";
    let da = collect(&db, decks.clone(), &pool, a, net.clone(), None, 1, 8);
    let dbits = collect(&db, decks, &pool, b, net, None, 1, 8);
    assert_same("omown=0 vs omitted", &da, &dbits);
}

#[test]
fn omown_without_oppm_bit_identical_to_absent() {
    let (db, decks, pool) = load();
    let net = bundled_net(&db);
    let a = "oracle=1,worlds=2,cands=8,anchors=4,mutate=2";
    let b = "oracle=1,worlds=2,cands=8,anchors=4,mutate=2,omown=1";
    let da = collect(&db, decks.clone(), &pool, a, net.clone(), None, 1, 8);
    let dbits = collect(&db, decks, &pool, b, net, None, 1, 8);
    assert_same("omown=1 without oppm vs omitted", &da, &dbits);
}

#[test]
fn oppm_parallel_search_bit_identical_to_inline() {
    let (db, decks, pool) = load();
    let net = bundled_net(&db);
    let opts = "oracle=1,worlds=2,cands=8,anchors=4,mutate=2,oppm=60,oppw=1,oppc=4";
    for deck_info in [DeckInfo::Closed, DeckInfo::Open] {
        let inline = collect_info(
            &db,
            decks.clone(),
            &pool,
            opts,
            net.clone(),
            None,
            1,
            8,
            deck_info,
        );
        for threads in [1usize, 4] {
            let par = collect_info(
                &db,
                decks.clone(),
                &pool,
                opts,
                net.clone(),
                Some(Arc::new(ThreadScorer::new(threads))),
                threads,
                8,
                deck_info,
            );
            assert_same(
                &format!("{opts} {deck_info:?} threads={threads}"),
                &inline,
                &par,
            );
        }
    }
}

#[test]
fn lean_zero_bit_identical_to_absent() {
    let (db, decks, pool) = load();
    let net = bundled_net(&db);
    let a = "oracle=1,worlds=2,cands=8,anchors=4,mutate=2,top2=5,top2w=2,top2sw=1,oppm=100,omown=1";
    let b = "oracle=1,worlds=2,cands=8,anchors=4,mutate=2,top2=5,top2w=2,top2sw=1,oppm=100,omown=1,lean=0";
    let da = collect(&db, decks.clone(), &pool, a, net.clone(), None, 1, 8);
    let dbits = collect(&db, decks, &pool, b, net, None, 1, 8);
    assert_same("lean=0 vs omitted", &da, &dbits);
}

#[test]
fn lean_without_combo_bit_identical_to_absent() {
    let (db, decks, pool) = load();
    let net = bundled_net(&db);
    let cases = [
        (
            "lean=1 without top2",
            "oracle=1,worlds=2,cands=8,anchors=4,mutate=2,oppm=100,omown=1",
            "oracle=1,worlds=2,cands=8,anchors=4,mutate=2,oppm=100,omown=1,lean=1",
        ),
        (
            "lean=1 without omown",
            "oracle=1,worlds=2,cands=8,anchors=4,mutate=2,top2=5,top2w=2,top2sw=1,oppm=100",
            "oracle=1,worlds=2,cands=8,anchors=4,mutate=2,top2=5,top2w=2,top2sw=1,oppm=100,lean=1",
        ),
        (
            "lean=1 with oppm=60",
            "oracle=1,worlds=2,cands=8,anchors=4,mutate=2,top2=5,top2w=2,top2sw=1,oppm=60,omown=1",
            "oracle=1,worlds=2,cands=8,anchors=4,mutate=2,top2=5,top2w=2,top2sw=1,oppm=60,omown=1,lean=1",
        ),
    ];
    for (label, a, b) in cases {
        let da = collect(&db, decks.clone(), &pool, a, net.clone(), None, 1, 8);
        let dbits = collect(&db, decks.clone(), &pool, b, net.clone(), None, 1, 8);
        assert_same(label, &da, &dbits);
    }
}

#[test]
fn lean_parallel_search_bit_identical_to_inline() {
    let (db, decks, pool) = load();
    let net = bundled_net(&db);
    let opts =
        "oracle=1,worlds=2,cands=8,anchors=4,mutate=2,top2=5,top2w=2,top2sw=1,oppm=100,omown=1,lean=1,oppw=1,oppc=4";
    let inline = collect(&db, decks.clone(), &pool, opts, net.clone(), None, 1, 8);
    for threads in [1usize, 4] {
        let par = collect(
            &db,
            decks.clone(),
            &pool,
            opts,
            net.clone(),
            Some(Arc::new(ThreadScorer::new(threads))),
            threads,
            8,
        );
        assert_same(&format!("{opts} threads={threads}"), &inline, &par);
    }
}

#[test]
fn omown_parallel_search_bit_identical_to_inline() {
    let (db, decks, pool) = load();
    let net = bundled_net(&db);
    let opts = "oracle=1,worlds=2,cands=8,anchors=4,mutate=2,oppm=100,omown=1,oppw=1,oppc=4";
    let inline = collect(&db, decks.clone(), &pool, opts, net.clone(), None, 1, 8);
    for threads in [1usize, 4] {
        let par = collect(
            &db,
            decks.clone(),
            &pool,
            opts,
            net.clone(),
            Some(Arc::new(ThreadScorer::new(threads))),
            threads,
            8,
        );
        assert_same(&format!("{opts} threads={threads}"), &inline, &par);
    }
}

#[test]
fn top2_parallel_search_bit_identical_to_inline() {
    let (db, decks, pool) = load();
    let net = bundled_net(&db);
    let opts = "oracle=2,worlds=4,cands=16,anchors=8,mutate=8,top2=5,top2w=3";
    for deck_info in [DeckInfo::Closed, DeckInfo::Open] {
        let inline = collect_info(
            &db,
            decks.clone(),
            &pool,
            opts,
            net.clone(),
            None,
            1,
            20,
            deck_info,
        );
        for threads in [1usize, 3, 8] {
            let par = collect_info(
                &db,
                decks.clone(),
                &pool,
                opts,
                net.clone(),
                Some(Arc::new(ThreadScorer::new(threads))),
                threads,
                20,
                deck_info,
            );
            assert_same(
                &format!("{opts} {deck_info:?} threads={threads}"),
                &inline,
                &par,
            );
        }
    }
}

struct SwapLeafScorer {
    inner: Arc<dyn PairScorer>,
    i: usize,
    j: usize,
}

impl PairScorer for SwapLeafScorer {
    fn begin(&self, ctx: &kestrel_engine::bot::ScoreCtx<'_>) {
        self.inner.begin(ctx);
    }

    fn score_pairs(
        &self,
        ctx: &kestrel_engine::bot::ScoreCtx<'_>,
        jobs: &[ScoreJob<'_>],
    ) -> Vec<f32> {
        self.inner.score_pairs(ctx, jobs)
    }

    fn score_leaves(
        &self,
        ctx: &kestrel_engine::bot::LeafSearchCtx<'_>,
        jobs: &[kestrel_engine::bot::LeafSearchJob<'_>],
    ) -> Vec<f32> {
        let mut v = self.inner.score_leaves(ctx, jobs);
        if self.i < v.len() && self.j < v.len() {
            v.swap(self.i, self.j);
        }
        v
    }

    fn end(&self) {
        self.inner.end();
    }
}

#[test]
fn swap_two_leaf_results_breaks_identity() {
    let (db, decks, pool) = load();
    let net = bundled_net(&db);
    let opts = "oracle=2,worlds=4,cands=16,anchors=8,mutate=8,top2=5,top2w=3";
    let inline = collect(&db, decks.clone(), &pool, opts, net.clone(), None, 1, 4);
    let sab = Arc::new(SwapLeafScorer {
        inner: inline_scorer(),
        i: 0,
        j: 1,
    }) as Arc<dyn PairScorer>;
    let swapped = collect(&db, decks, &pool, opts, net, Some(sab), 1, 4);
    assert_ne!(
        inline, swapped,
        "swapping two leaf results must change plan/mix/value/rng"
    );
}

#[test]
fn om_jobs_and_prediction_round_trip() {
    use kestrel_engine::bot::{
        decode_om_jobs, decode_prediction, encode_om_jobs, encode_prediction, OppModelCtx,
        OppModelJob, OppPrediction,
    };
    let (db, decks, pool) = load();
    let mut st = game::new_game(
        &db,
        &Setup {
            decks,
            location_pool: pool.clone(),
            seed: 3,
        },
    );
    game::mulligan(&db, &mut st, 0, 0);
    game::mulligan(&db, &mut st, 1, 0);
    let worlds = vec![st.clone(), st];
    let jobs = vec![
        OppModelJob { world: 0, seed: 11 },
        OppModelJob { world: 1, seed: 22 },
    ];
    let weights = EvalWeights::v2();
    let ctx = OppModelCtx {
        worlds: &worlds,
        db: &db,
        opp: 1,
        loc_pool: &pool,
        weights: &weights,
        net: None,
        deck_info: DeckInfo::Closed,
        prior: None,
        oppw: 2,
        oppc: 8,
    };
    let bytes = encode_om_jobs(&jobs, &ctx, 9);
    let blob = decode_om_jobs(&bytes).expect("om jobs");
    assert_eq!(blob.decision_id, 9);
    assert_eq!(blob.opp, 1);
    assert_eq!(blob.oppw, 2);
    assert_eq!(blob.oppc, 8);
    assert_eq!(blob.jobs, vec![(0, 11), (1, 22)]);
    let pred = OppPrediction {
        plans: vec![Vec::new(), vec![]],
        probs: vec![0.25, 0.75],
    };
    let enc = encode_prediction(&pred);
    let back = decode_prediction(&enc).expect("pred");
    assert_eq!(back, pred);
}
