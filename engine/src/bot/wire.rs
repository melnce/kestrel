//! Complete world / job encoding for helper transfer.
//!
//! Snapshot serde skips `known_hand`, `known_deck`, `triggers`, `revealing`,
//! and `planned_aside`. Search worlds must round-trip those fields exactly.

use serde::{Deserialize, Serialize};

use crate::bot::eval::EvalWeights;
use crate::bot::score::ScoreJob;
use crate::db::CardId;
use crate::plan::Plan;
use crate::state::{HandCard, State, TriggerBook, Uid};

const WORLD_MAGIC: &[u8; 4] = b"KWD2";
const JOBS_MAGIC: &[u8; 4] = b"KJP2";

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

/// Pointer-identity intern table for one decision. New plans are cloned once
/// and JSON-encoded only when first seen.
#[derive(Default)]
pub struct PlanIntern {
    ptrs: Vec<usize>,
    owned: Vec<Plan>,
}

impl PlanIntern {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn intern(&mut self, p: &Plan) -> u16 {
        intern_plan_ptr(&mut self.ptrs, &mut self.owned, p)
    }

    pub fn len(&self) -> usize {
        self.owned.len()
    }
}

fn intern_plan_ptr(ptrs: &mut Vec<usize>, owned: &mut Vec<Plan>, p: &Plan) -> u16 {
    let ptr = p as *const Plan as usize;
    if let Some(i) = ptrs.iter().position(|&q| q == ptr) {
        i as u16
    } else {
        let i = owned.len();
        ptrs.push(ptr);
        owned.push(p.clone());
        i as u16
    }
}

/// Intern plans by pointer identity, then emit (world, mine_idx, theirs_idx) jobs.
pub fn encode_jobs(jobs: &[ScoreJob<'_>]) -> Vec<u8> {
    encode_jobs_delta(&mut PlanIntern::default(), 0, jobs)
}

/// Encode `jobs` against a cumulative intern table. Only plans interned in this
/// call are JSON-encoded; indices refer to the full table.
pub fn encode_jobs_delta(
    intern: &mut PlanIntern,
    decision_id: u32,
    jobs: &[ScoreJob<'_>],
) -> Vec<u8> {
    let mut triples = Vec::with_capacity(jobs.len());
    for j in jobs {
        let mi = intern.intern(j.mine);
        let ti = intern.intern(j.theirs);
        triples.push((j.world as u16, mi, ti));
    }
    let mut buf = Vec::new();
    buf.extend_from_slice(JOBS_MAGIC);
    put_u32(&mut buf, decision_id);
    // Full intern table each batch (indices are cumulative). Helpers replace
    // their table so a missed delta cannot score the wrong plans.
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

/// Owned jobs after decode. `new_plans` appends onto the helper table;
/// `jobs` indices are into that table after the append.
pub struct JobsBlob {
    pub decision_id: u32,
    pub new_plans: Vec<Plan>,
    pub jobs: Vec<(usize, usize, usize)>,
}

pub fn decode_jobs(bytes: &[u8]) -> Result<JobsBlob, String> {
    if bytes.len() < 12 || &bytes[0..4] != JOBS_MAGIC {
        return Err("jobs: bad magic".into());
    }
    let mut i = 4;
    let decision_id = get_u32(bytes, &mut i)?;
    let n_plans = get_u32(bytes, &mut i)? as usize;
    let mut new_plans = Vec::with_capacity(n_plans);
    for _ in 0..n_plans {
        let len = get_u32(bytes, &mut i)? as usize;
        let blob = get_slice(bytes, &mut i, len)?;
        let p: Plan = serde_json::from_slice(blob).map_err(|e| format!("plan: {e}"))?;
        new_plans.push(p);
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
        new_plans,
        jobs,
    })
}
