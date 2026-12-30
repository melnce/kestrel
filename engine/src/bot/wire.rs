//! Complete world / job encoding for helper transfer.
//!
//! Snapshot serde skips `known_hand`, `known_deck`, `triggers`, `revealing`,
//! `planned_aside`, `face_down_hand`, and `face_down_seq`. Search worlds must
//! round-trip those fields exactly.

use std::collections::HashMap;

use serde::{Deserialize, Serialize};

use crate::bot::eval::EvalWeights;
use crate::bot::hidden::{DeckInfo, OppPrior};
use crate::bot::score::{
    group_leaf_jobs, LeafSearchCtx, LeafSearchJob, OppModelCtx, OppModelJob, OppPrediction,
    ScoreJob,
};
use crate::db::{CardId, LocId};
use crate::plan::Plan;
use crate::state::{HandCard, State, TriggerBook, Uid};

const WORLD_MAGIC: &[u8; 4] = b"KWD2";
const JOBS_MAGIC: &[u8; 4] = b"KJP2";
const LEAF_MAGIC: &[u8; 4] = b"KLJ1";
const OM_MAGIC: &[u8; 4] = b"KOM1";

/// Overlay of fields `State`'s serde skips, plus the snapshotted body.
#[derive(Clone, Debug, Serialize, Deserialize)]
struct CompleteWire {
    state: State,
    known_hand: [Vec<(Uid, CardId)>; 2],
    known_deck: [Vec<CardId>; 2],
    triggers_remaining: u32,
    triggers_hits: u32,
    triggers_fired: u32,
    triggers_max: u32,
    revealing: Option<Uid>,
    planned_aside: [Vec<HandCard>; 2],
    face_down_hand: [[[Uid; 3]; 3]; 2],
    face_down_seq: [[[u8; 3]; 3]; 2],
}

impl CompleteWire {
    fn from_state(st: &State) -> Self {
        CompleteWire {
            state: st.clone(),
            known_hand: st.known_hand.clone(),
            known_deck: st.known_deck.clone(),
            triggers_remaining: st.triggers.remaining,
            triggers_hits: st.triggers.hits,
            triggers_fired: st.triggers.fired,
            triggers_max: st.triggers.max,
            revealing: st.revealing,
            planned_aside: st.planned_aside.clone(),
            face_down_hand: st.face_down_hand,
            face_down_seq: st.face_down_seq,
        }
    }

    fn into_state(mut self) -> State {
        self.state.known_hand = self.known_hand;
        self.state.known_deck = self.known_deck;
        self.state.triggers = TriggerBook {
            remaining: self.triggers_remaining,
            hits: self.triggers_hits,
            fired: self.triggers_fired,
            max: self.triggers_max,
        };
        self.state.revealing = self.revealing;
        self.state.planned_aside = self.planned_aside;
        self.state.face_down_hand = self.face_down_hand;
        self.state.face_down_seq = self.face_down_seq;
        self.state
    }
}

/// Encode a planning-phase world including skip-serialized bookkeeping.
pub fn encode_complete(st: &State) -> Vec<u8> {
    serde_json::to_vec(&CompleteWire::from_state(st)).expect("complete state json")
}

/// Inverse of [`encode_complete`].
pub fn decode_complete(bytes: &[u8]) -> Result<State, String> {
    let wire: CompleteWire =
        serde_json::from_slice(bytes).map_err(|e| format!("complete state: {e}"))?;
    Ok(wire.into_state())
}

/// `EvalWeights` as 12 little-endian f32s in struct-declaration order.
pub fn encode_weights(w: &EvalWeights) -> [f32; 12] {
    let EvalWeights {
        destroyed,
        barrier_hp,
        near_break,
        barrier_sq,
        unit_power,
        unit_health,
        unblocked,
        hand,
        fatigue,
        deck,
        max_mana,
        bonus_next_round,
    } = w;
    [
        *destroyed,
        *barrier_hp,
        *near_break,
        *barrier_sq,
        *unit_power,
        *unit_health,
        *unblocked,
        *hand,
        *fatigue,
        *deck,
        *max_mana,
        *bonus_next_round,
    ]
}

pub fn decode_weights(xs: &[f32; 12]) -> EvalWeights {
    EvalWeights {
        destroyed: xs[0],
        barrier_hp: xs[1],
        near_break: xs[2],
        barrier_sq: xs[3],
        unit_power: xs[4],
        unit_health: xs[5],
        unblocked: xs[6],
        hand: xs[7],
        fatigue: xs[8],
        deck: xs[9],
        max_mana: xs[10],
        bonus_next_round: xs[11],
    }
}

fn put_u32(buf: &mut Vec<u8>, x: u32) {
    buf.extend_from_slice(&x.to_le_bytes());
}

fn put_u16(buf: &mut Vec<u8>, x: u16) {
    buf.extend_from_slice(&x.to_le_bytes());
}

fn get_u32(bytes: &[u8], i: &mut usize) -> Result<u32, String> {
    let start = *i;
    let end = start.checked_add(4).ok_or("truncated u32")?;
    if end > bytes.len() {
        return Err("truncated u32".into());
    }
    *i = end;
    Ok(u32::from_le_bytes(bytes[start..end].try_into().unwrap()))
}

fn get_u16(bytes: &[u8], i: &mut usize) -> Result<u16, String> {
    let start = *i;
    let end = start.checked_add(2).ok_or("truncated u16")?;
    if end > bytes.len() {
        return Err("truncated u16".into());
    }
    *i = end;
    Ok(u16::from_le_bytes(bytes[start..end].try_into().unwrap()))
}

fn get_slice<'a>(bytes: &'a [u8], i: &mut usize, n: usize) -> Result<&'a [u8], String> {
    let start = *i;
    let end = start.checked_add(n).ok_or("truncated blob")?;
    if end > bytes.len() {
        return Err("truncated blob".into());
    }
    *i = end;
    Ok(&bytes[start..end])
}

/// Worlds blob: magic, decision id, `me`, `use_net`, 12 weights, then length-prefixed worlds.
pub fn encode_worlds(
    worlds: &[State],
    me: usize,
    weights: &EvalWeights,
    use_net: bool,
    decision_id: u32,
) -> Vec<u8> {
    let mut buf = Vec::new();
    buf.extend_from_slice(WORLD_MAGIC);
    put_u32(&mut buf, decision_id);
    buf.push(me as u8);
    buf.push(u8::from(use_net));
    for x in encode_weights(weights) {
        buf.extend_from_slice(&x.to_le_bytes());
    }
    put_u32(&mut buf, worlds.len() as u32);
    for w in worlds {
        let blob = encode_complete(w);
        put_u32(&mut buf, blob.len() as u32);
        buf.extend_from_slice(&blob);
    }
    buf
}

pub struct WorldsBlob {
    pub decision_id: u32,
    pub worlds: Vec<State>,
    pub me: usize,
    pub weights: EvalWeights,
    pub use_net: bool,
}

pub fn decode_worlds(bytes: &[u8]) -> Result<WorldsBlob, String> {
    if bytes.len() < 4 + 4 + 2 + 12 * 4 + 4 || &bytes[0..4] != WORLD_MAGIC {
        return Err("worlds: bad magic".into());
    }
    let mut i = 4;
    let decision_id = get_u32(bytes, &mut i)?;
    let me = bytes[i] as usize;
    i += 1;
    let use_net = bytes[i] != 0;
    i += 1;
    let mut wts = [0.0f32; 12];
    for slot in &mut wts {
        let raw = get_slice(bytes, &mut i, 4)?;
        *slot = f32::from_le_bytes(raw.try_into().unwrap());
    }
    let n = get_u32(bytes, &mut i)? as usize;
    let mut worlds = Vec::with_capacity(n);
    for _ in 0..n {
        let len = get_u32(bytes, &mut i)? as usize;
        let blob = get_slice(bytes, &mut i, len)?;
        worlds.push(decode_complete(blob)?);
    }
    Ok(WorldsBlob {
        decision_id,
        worlds,
        me,
        weights: decode_weights(&wts),
        use_net,
    })
}

/// Intern `p` by address into this batch's table.
///
/// An address identifies a plan only while the batch borrows it. Climb
/// extensions and mutate neighbours are freed after the batch, so a table
/// that outlives the batch can map a recycled address to the wrong plan.
/// First-seen order of `owned` matches the historical linear scan, so the
/// encoded bytes stay identical.
struct InternTable {
    index: HashMap<usize, u16>,
    owned: Vec<Plan>,
}

impl InternTable {
    fn new() -> Self {
        Self {
            index: HashMap::new(),
            owned: Vec::new(),
        }
    }

    fn intern(&mut self, p: &Plan) -> u16 {
        let ptr = p as *const Plan as usize;
        if let Some(&i) = self.index.get(&ptr) {
            return i;
        }
        let i = self.owned.len();
        if i > u16::MAX as usize {
            panic!("intern table has {i} plans; wire index is u16");
        }
        let idx = i as u16;
        self.index.insert(ptr, idx);
        self.owned.push(p.clone());
        idx
    }
}

/// Intern table length stored in a pair-jobs or leaf-jobs blob.
pub fn encoded_intern_len(bytes: &[u8]) -> u32 {
    if bytes.len() >= 12 && &bytes[0..4] == JOBS_MAGIC {
        return u32::from_le_bytes(bytes[8..12].try_into().unwrap());
    }
    if bytes.len() >= 13 && &bytes[0..4] == LEAF_MAGIC {
        let mut i = 4 + 4 + 2 + 2 + 1;
        if get_ids(bytes, &mut i).is_err() {
            return 0;
        }
        if decode_prior(bytes, &mut i).is_err() {
            return 0;
        }
        return get_u32(bytes, &mut i).unwrap_or(0);
    }
    0
}

/// Intern this batch's plans by pointer identity, then emit
/// `(world, mine_idx, theirs_idx)` jobs. The intern table is thrown away
/// with the call; the next batch builds a fresh one.
pub fn encode_jobs(jobs: &[ScoreJob<'_>], decision_id: u32) -> Vec<u8> {
    let mut intern = InternTable::new();
    let mut triples = Vec::with_capacity(jobs.len());
    for j in jobs {
        let mi = intern.intern(j.mine);
        let ti = intern.intern(j.theirs);
        triples.push((j.world as u16, mi, ti));
    }
    let mut buf = Vec::new();
    buf.extend_from_slice(JOBS_MAGIC);
    put_u32(&mut buf, decision_id);
    put_u32(&mut buf, intern.owned.len() as u32);
    for p in intern.owned.iter() {
        let json = serde_json::to_vec(p).expect("plan json");
        put_u32(&mut buf, json.len() as u32);
        buf.extend_from_slice(&json);
    }
    put_u32(&mut buf, triples.len() as u32);
    for (w, a, b) in triples {
        put_u16(&mut buf, w);
        put_u16(&mut buf, a);
        put_u16(&mut buf, b);
    }
    buf
}

/// Owned jobs after decode. `plans` is this batch's intern table;
/// `jobs` indices are into that table.
pub struct JobsBlob {
    pub decision_id: u32,
    pub plans: Vec<Plan>,
    pub jobs: Vec<(usize, usize, usize)>,
}

pub fn decode_jobs(bytes: &[u8]) -> Result<JobsBlob, String> {
    if bytes.len() < 12 || &bytes[0..4] != JOBS_MAGIC {
        return Err("jobs: bad magic".into());
    }
    let mut i = 4;
    let decision_id = get_u32(bytes, &mut i)?;
    let n_plans = get_u32(bytes, &mut i)? as usize;
    let mut plans = Vec::with_capacity(n_plans);
    for _ in 0..n_plans {
        let len = get_u32(bytes, &mut i)? as usize;
        let blob = get_slice(bytes, &mut i, len)?;
        let p: Plan = serde_json::from_slice(blob).map_err(|e| format!("plan: {e}"))?;
        plans.push(p);
    }
    let n_jobs = get_u32(bytes, &mut i)? as usize;
    let mut jobs = Vec::with_capacity(n_jobs);
    for _ in 0..n_jobs {
        let w = get_u16(bytes, &mut i)? as usize;
        let a = get_u16(bytes, &mut i)? as usize;
        let b = get_u16(bytes, &mut i)? as usize;
        jobs.push((w, a, b));
    }
    Ok(JobsBlob {
        decision_id,
        plans,
        jobs,
    })
}

fn put_u64(buf: &mut Vec<u8>, x: u64) {
    buf.extend_from_slice(&x.to_le_bytes());
}

fn get_u64(bytes: &[u8], i: &mut usize) -> Result<u64, String> {
    let start = *i;
    let end = start.checked_add(8).ok_or("truncated u64")?;
    if end > bytes.len() {
        return Err("truncated u64".into());
    }
    *i = end;
    Ok(u64::from_le_bytes(bytes[start..end].try_into().unwrap()))
}

fn put_ids(buf: &mut Vec<u8>, ids: &[u16]) {
    put_u32(buf, ids.len() as u32);
    for id in ids {
        put_u16(buf, *id);
    }
}

fn get_ids(bytes: &[u8], i: &mut usize) -> Result<Vec<u16>, String> {
    let n = get_u32(bytes, i)? as usize;
    let mut v = Vec::with_capacity(n);
    for _ in 0..n {
        v.push(get_u16(bytes, i)?);
    }
    Ok(v)
}

fn encode_prior(buf: &mut Vec<u8>, prior: Option<&OppPrior>) {
    match prior {
        None => buf.push(0),
        Some(p) => {
            buf.push(1);
            buf.extend_from_slice(&p.known_deck_weight.to_le_bytes());
            put_ids(buf, &p.pool);
            put_ids(buf, &p.generated);
            put_u32(buf, p.known_decks.len() as u32);
            for d in &p.known_decks {
                put_ids(buf, d);
            }
        }
    }
}

fn decode_prior(bytes: &[u8], i: &mut usize) -> Result<Option<OppPrior>, String> {
    if *i >= bytes.len() {
        return Err("truncated prior flag".into());
    }
    let flag = bytes[*i];
    *i += 1;
    if flag == 0 {
        return Ok(None);
    }
    let raw = get_slice(bytes, i, 4)?;
    let weight = f32::from_le_bytes(raw.try_into().unwrap());
    let pool = get_ids(bytes, i)?;
    let generated = get_ids(bytes, i)?;
    let n_decks = get_u32(bytes, i)? as usize;
    let mut known_decks = Vec::with_capacity(n_decks);
    for _ in 0..n_decks {
        known_decks.push(get_ids(bytes, i)?);
    }
    Ok(Some(OppPrior {
        pool,
        known_decks,
        known_deck_weight: weight,
        generated,
        weighted: None,
        exclude: Vec::new(),
    }))
}

/// One unique `(world, mine, theirs)` leaf with the seats that search it.
pub struct EncodedLeaf {
    pub world: usize,
    pub mine: usize,
    pub theirs: usize,
    pub seats: Vec<EncodedLeafSeat>,
}

pub struct EncodedLeafSeat {
    pub seat: usize,
    pub seed: u64,
    pub out_index: usize,
}

/// Owned leaf-search batch after decode.
pub struct LeafJobsBlob {
    pub decision_id: u32,
    pub sub_worlds: usize,
    pub sub_cands: usize,
    pub deck_info: DeckInfo,
    pub loc_pool: Vec<LocId>,
    pub prior: Option<OppPrior>,
    pub plans: Vec<Plan>,
    pub leaves: Vec<EncodedLeaf>,
    pub n_jobs: usize,
}

pub fn is_leaf_jobs(bytes: &[u8]) -> bool {
    bytes.len() >= 4 && &bytes[0..4] == LEAF_MAGIC
}

/// Intern plans, group unique leaves, and emit loc_pool / prior / sub-search
/// options so helpers can run the same next-round search as the coordinator.
pub fn encode_leaf_jobs(
    jobs: &[LeafSearchJob<'_>],
    ctx: &LeafSearchCtx<'_>,
    decision_id: u32,
) -> Vec<u8> {
    let groups = group_leaf_jobs(jobs);
    let mut intern = InternTable::new();
    let mut leaves = Vec::with_capacity(groups.len());
    for g in &groups {
        let mi = intern.intern(g.mine);
        let ti = intern.intern(g.theirs);
        let seats: Vec<EncodedLeafSeat> = g
            .seats
            .iter()
            .map(|s| EncodedLeafSeat {
                seat: s.seat,
                seed: s.seed,
                out_index: s.job,
            })
            .collect();
        leaves.push((g.world as u16, mi, ti, seats));
    }
    let mut buf = Vec::new();
    buf.extend_from_slice(LEAF_MAGIC);
    put_u32(&mut buf, decision_id);
    put_u16(&mut buf, ctx.sub_worlds as u16);
    put_u16(&mut buf, ctx.sub_cands as u16);
    buf.push(match ctx.deck_info {
        DeckInfo::Open => 0,
        DeckInfo::Closed => 1,
    });
    put_ids(&mut buf, ctx.loc_pool);
    encode_prior(&mut buf, ctx.prior);
    put_u32(&mut buf, intern.owned.len() as u32);
    for p in &intern.owned {
        let json = serde_json::to_vec(p).expect("plan json");
        put_u32(&mut buf, json.len() as u32);
        buf.extend_from_slice(&json);
    }
    put_u32(&mut buf, leaves.len() as u32);
    for (world, mi, ti, seats) in &leaves {
        put_u16(&mut buf, *world);
        put_u16(&mut buf, *mi);
        put_u16(&mut buf, *ti);
        buf.push(seats.len() as u8);
        for s in seats {
            buf.push(s.seat as u8);
            put_u64(&mut buf, s.seed);
            put_u16(&mut buf, s.out_index as u16);
        }
    }
    put_u32(&mut buf, jobs.len() as u32);
    buf
}

pub fn decode_leaf_jobs(bytes: &[u8]) -> Result<LeafJobsBlob, String> {
    if bytes.len() < 12 || &bytes[0..4] != LEAF_MAGIC {
        return Err("leaf jobs: bad magic".into());
    }
    let mut i = 4;
    let decision_id = get_u32(bytes, &mut i)?;
    let sub_worlds = get_u16(bytes, &mut i)? as usize;
    let sub_cands = get_u16(bytes, &mut i)? as usize;
    if i >= bytes.len() {
        return Err("truncated deck_info".into());
    }
    let deck_info = match bytes[i] {
        0 => DeckInfo::Open,
        1 => DeckInfo::Closed,
        other => return Err(format!("leaf jobs: deck_info {other}")),
    };
    i += 1;
    let loc_pool = get_ids(bytes, &mut i)?;
    let prior = decode_prior(bytes, &mut i)?;
    let n_plans = get_u32(bytes, &mut i)? as usize;
    let mut plans = Vec::with_capacity(n_plans);
    for _ in 0..n_plans {
        let len = get_u32(bytes, &mut i)? as usize;
        let blob = get_slice(bytes, &mut i, len)?;
        let p: Plan = serde_json::from_slice(blob).map_err(|e| format!("plan: {e}"))?;
        plans.push(p);
    }
    let n_leaves = get_u32(bytes, &mut i)? as usize;
    let mut leaves = Vec::with_capacity(n_leaves);
    for _ in 0..n_leaves {
        let world = get_u16(bytes, &mut i)? as usize;
        let mine = get_u16(bytes, &mut i)? as usize;
        let theirs = get_u16(bytes, &mut i)? as usize;
        if i >= bytes.len() {
            return Err("truncated n_seats".into());
        }
        let n_seats = bytes[i] as usize;
        i += 1;
        let mut seats = Vec::with_capacity(n_seats);
        for _ in 0..n_seats {
            if i >= bytes.len() {
                return Err("truncated seat".into());
            }
            let seat = bytes[i] as usize;
            i += 1;
            let seed = get_u64(bytes, &mut i)?;
            let out_index = get_u16(bytes, &mut i)? as usize;
            seats.push(EncodedLeafSeat {
                seat,
                seed,
                out_index,
            });
        }
        leaves.push(EncodedLeaf {
            world,
            mine,
            theirs,
            seats,
        });
    }
    let n_jobs = get_u32(bytes, &mut i)? as usize;
    Ok(LeafJobsBlob {
        decision_id,
        sub_worlds,
        sub_cands,
        deck_info,
        loc_pool,
        prior,
        plans,
        leaves,
        n_jobs,
    })
}

/// Owned opponent-model batch after decode.
pub struct OppJobsBlob {
    pub decision_id: u32,
    pub opp: usize,
    pub oppw: usize,
    pub oppc: usize,
    pub deck_info: DeckInfo,
    pub loc_pool: Vec<LocId>,
    pub prior: Option<OppPrior>,
    pub jobs: Vec<(usize, u64)>,
}

pub fn is_om_jobs(bytes: &[u8]) -> bool {
    bytes.len() >= 4 && &bytes[0..4] == OM_MAGIC
}

/// Encode one nested search per sampled world (seed + opp-seat options).
pub fn encode_om_jobs(jobs: &[OppModelJob], ctx: &OppModelCtx<'_>, decision_id: u32) -> Vec<u8> {
    let mut buf = Vec::new();
    buf.extend_from_slice(OM_MAGIC);
    put_u32(&mut buf, decision_id);
    buf.push(ctx.opp as u8);
    put_u16(&mut buf, ctx.oppw as u16);
    put_u16(&mut buf, ctx.oppc as u16);
    buf.push(match ctx.deck_info {
        DeckInfo::Open => 0,
        DeckInfo::Closed => 1,
    });
    put_ids(&mut buf, ctx.loc_pool);
    encode_prior(&mut buf, ctx.prior);
    put_u32(&mut buf, jobs.len() as u32);
    for j in jobs {
        put_u16(&mut buf, j.world as u16);
        put_u64(&mut buf, j.seed);
    }
    buf
}

pub fn decode_om_jobs(bytes: &[u8]) -> Result<OppJobsBlob, String> {
    if bytes.len() < 12 || &bytes[0..4] != OM_MAGIC {
        return Err("om jobs: bad magic".into());
    }
    let mut i = 4;
    let decision_id = get_u32(bytes, &mut i)?;
    if i >= bytes.len() {
        return Err("truncated opp".into());
    }
    let opp = bytes[i] as usize;
    i += 1;
    let oppw = get_u16(bytes, &mut i)? as usize;
    let oppc = get_u16(bytes, &mut i)? as usize;
    if i >= bytes.len() {
        return Err("truncated deck_info".into());
    }
    let deck_info = match bytes[i] {
        0 => DeckInfo::Open,
        1 => DeckInfo::Closed,
        other => return Err(format!("om jobs: deck_info {other}")),
    };
    i += 1;
    let loc_pool = get_ids(bytes, &mut i)?;
    let prior = decode_prior(bytes, &mut i)?;
    let n = get_u32(bytes, &mut i)? as usize;
    let mut jobs = Vec::with_capacity(n);
    for _ in 0..n {
        let world = get_u16(bytes, &mut i)? as usize;
        let seed = get_u64(bytes, &mut i)?;
        jobs.push((world, seed));
    }
    Ok(OppJobsBlob {
        decision_id,
        opp,
        oppw,
        oppc,
        deck_info,
        loc_pool,
        prior,
        jobs,
    })
}

/// Length-prefixed plans plus little-endian f32 probabilities.
pub fn encode_prediction(pred: &OppPrediction) -> Vec<u8> {
    let mut buf = Vec::new();
    put_u32(&mut buf, pred.plans.len() as u32);
    for (p, q) in pred.plans.iter().zip(&pred.probs) {
        let json = serde_json::to_vec(p).expect("plan json");
        put_u32(&mut buf, json.len() as u32);
        buf.extend_from_slice(&json);
        buf.extend_from_slice(&q.to_le_bytes());
    }
    buf
}

pub fn decode_prediction(bytes: &[u8]) -> Result<OppPrediction, String> {
    let mut i = 0;
    let n = get_u32(bytes, &mut i)? as usize;
    let mut plans = Vec::with_capacity(n);
    let mut probs = Vec::with_capacity(n);
    for _ in 0..n {
        let len = get_u32(bytes, &mut i)? as usize;
        let blob = get_slice(bytes, &mut i, len)?;
        let p: Plan = serde_json::from_slice(blob).map_err(|e| format!("om plan: {e}"))?;
        plans.push(p);
        let raw = get_slice(bytes, &mut i, 4)?;
        probs.push(f32::from_le_bytes(raw.try_into().unwrap()));
    }
    Ok(OppPrediction { plans, probs })
}

#[cfg(test)]
mod intern_tests {
    use super::*;
    use crate::plan::Play;

    /// Historical linear scan. First-seen order must match [`InternTable`].
    fn intern_plan_ptr_linear(ptrs: &mut Vec<usize>, owned: &mut Vec<Plan>, p: &Plan) -> u16 {
        let ptr = p as *const Plan as usize;
        if let Some(i) = ptrs.iter().position(|&q| q == ptr) {
            i as u16
        } else {
            let i = owned.len();
            if i > u16::MAX as usize {
                panic!("intern table has {i} plans; wire index is u16");
            }
            ptrs.push(ptr);
            owned.push(p.clone());
            i as u16
        }
    }

    fn encode_jobs_linear(jobs: &[ScoreJob<'_>], decision_id: u32) -> Vec<u8> {
        let mut ptrs = Vec::new();
        let mut owned = Vec::new();
        let mut triples = Vec::with_capacity(jobs.len());
        for j in jobs {
            let mi = intern_plan_ptr_linear(&mut ptrs, &mut owned, j.mine);
            let ti = intern_plan_ptr_linear(&mut ptrs, &mut owned, j.theirs);
            triples.push((j.world as u16, mi, ti));
        }
        let mut buf = Vec::new();
        buf.extend_from_slice(JOBS_MAGIC);
        put_u32(&mut buf, decision_id);
        put_u32(&mut buf, owned.len() as u32);
        for p in owned.iter() {
            let json = serde_json::to_vec(p).expect("plan json");
            put_u32(&mut buf, json.len() as u32);
            buf.extend_from_slice(&json);
        }
        put_u32(&mut buf, triples.len() as u32);
        for (w, a, b) in triples {
            put_u16(&mut buf, w);
            put_u16(&mut buf, a);
            put_u16(&mut buf, b);
        }
        buf
    }

    fn move_plan(unit: u32, l: u8, s: u8) -> Plan {
        vec![Play::Move { unit, l, s }]
    }

    #[test]
    fn hash_intern_bytes_match_linear_with_repeated_plans() {
        let mine: Vec<Plan> = (0u32..32).map(|i| move_plan(i, 0, 0)).collect();
        let theirs: Vec<Plan> = (0u32..32).map(|i| move_plan(100 + i, 1, 1)).collect();
        let mut jobs = Vec::with_capacity(8 * 32 * 32);
        for w in 0..8usize {
            for i in 0..32 {
                for j in 0..32 {
                    jobs.push(ScoreJob {
                        world: w,
                        mine: &mine[i],
                        theirs: &theirs[j],
                    });
                }
            }
        }
        let hashed = encode_jobs(&jobs, 7);
        let linear = encode_jobs_linear(&jobs, 7);
        assert_eq!(
            hashed, linear,
            "hash intern must emit the same bytes as the linear scan"
        );
        assert_eq!(encoded_intern_len(&[]), 0);
        let blob = decode_jobs(&hashed).expect("jobs");
        assert_eq!(blob.plans.len(), 64, "32 mine + 32 theirs pointers");
        assert_eq!(encoded_intern_len(&hashed), 64);
        assert_eq!(blob.jobs.len(), 8 * 32 * 32);
        // First-seen: mine[0], then theirs[0], theirs[1], …; mine[1] after all theirs.
        assert_eq!(blob.jobs[0], (0, 0, 1));
        assert_eq!(blob.jobs[1], (0, 0, 2));
        assert_eq!(blob.jobs[32], (0, 33, 1));
    }
}
