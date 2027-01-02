/** SharedArrayBuffer protocol for helper pair-scoring. Coordinator only. */

export const CHUNK = 8;
/** Leaf searches steal one unique (world, plan, plan) at a time. */
export const LEAF_CHUNK = 1;
/** Max encoded opponent-mix blob per world (plans + probabilities). */
export const OM_SLOT = 32_768;

/**
 * Awake-time hang limit. A batch (or worlds handshake) is hung only after this
 * much *awake* time without progress. Suspended tabs add at most
 * {@link AWAKE_SLICE_MS} per wait-loop iteration.
 */
export const HANG_MS = 20_000;
/** Helper init uses a longer awake-time budget (wasm compile can be slow). */
export const HELPER_START_MS = 60_000;
/** Cap on real elapsed time credited per wait-loop iteration. */
export const AWAKE_SLICE_MS = 200;

export const OFF = {
  wake: 0,
  next: 1,
  remaining: 2,
  done: 3,
  error: 4,
  jobStart: 5,
  jobEnd: 6,
  chunk: 7,
  nJobs: 8,
  die: 9,
  completed: 10,
} as const;

export const HEADER_INTS = 16;

export function helperCount(hw = navigator.hardwareConcurrency || 1, override?: number): number {
  if (override != null && Number.isFinite(override)) {
    return Math.max(0, Math.min(8, Math.floor(override)));
  }
  return Math.max(0, Math.min(8, (hw | 0) - 2));
}

export function parseParFlags(search: string): {
  helpers?: number;
  large: boolean;
  top2: boolean;
  top2Off: boolean;
  oppm?: number;
  omown?: number;
  lean?: number;
  forceOff: boolean;
  blockHelpers: boolean;
} {
  const q = new URLSearchParams(search.startsWith("?") ? search.slice(1) : search);
  const helpersRaw = q.get("helpers");
  const helpers = helpersRaw != null ? Number(helpersRaw) : undefined;
  const top2Raw = q.get("top2");
  const oppmRaw = q.get("oppm");
  const oppmNum = oppmRaw != null ? Number(oppmRaw) : undefined;
  const oppm =
    oppmNum != null && Number.isFinite(oppmNum) && oppmNum >= 0 && oppmNum <= 100
      ? Math.floor(oppmNum)
      : undefined;
  const omownRaw = q.get("omown");
  const omownNum = omownRaw != null ? Number(omownRaw) : undefined;
  const omown =
    omownNum != null && Number.isFinite(omownNum) && (omownNum === 0 || omownNum === 1)
      ? omownNum
      : undefined;
  const leanRaw = q.get("lean");
  const leanNum = leanRaw != null ? Number(leanRaw) : undefined;
  const lean =
    leanNum != null && Number.isFinite(leanNum) && (leanNum === 0 || leanNum === 1)
      ? leanNum
      : undefined;
  return {
    helpers: helpers != null && Number.isFinite(helpers) ? helpers : undefined,
    large: q.get("bigsearch") === "1" || q.get("bigsearch") === "true",
    top2: top2Raw === "1" || top2Raw === "true",
    top2Off: top2Raw === "0" || top2Raw === "false",
    oppm,
    omown,
    lean,
    forceOff: q.get("par") === "0" || q.get("par") === "off",
    blockHelpers: q.get("par") === "block",
  };
}

export function allocSab(nJobs: number): {
  sab: SharedArrayBuffer;
  ia: Int32Array;
  results: Float32Array;
  filled: Uint8Array;
} {
  const raw = HEADER_INTS * 4 + nJobs * 4 + nJobs;
  const sab = new SharedArrayBuffer(raw + ((4 - (raw % 4)) % 4));
  const ia = new Int32Array(sab, 0, HEADER_INTS);
  const results = new Float32Array(sab, HEADER_INTS * 4, nJobs);
  const filled = new Uint8Array(sab, HEADER_INTS * 4 + nJobs * 4, nJobs);
  ia[OFF.nJobs] = nJobs;
  ia[OFF.chunk] = CHUNK;
  return { sab, ia, results, filled };
}

/**
 * Credit one wait-loop iteration toward a hang. `elapsedMs` is wall time since
 * the previous iteration; only `min(elapsed, sliceMs)` counts as awake, so a
 * long suspend adds at most one slice. Any progress resets the awake clock.
 */
export function hangTick(
  awakeMs: number,
  elapsedMs: number,
  progress: boolean,
  hangMs = HANG_MS,
  sliceMs = AWAKE_SLICE_MS,
): { awakeMs: number; hung: boolean } {
  if (progress) return { awakeMs: 0, hung: false };
  const next = awakeMs + Math.min(Math.max(0, elapsedMs), sliceMs);
  return { awakeMs: next, hung: next >= hangMs };
}

function waitLoop(
  done: () => boolean,
  progressKey: () => string,
  hangMs: number,
  park: (ms: number) => void,
): boolean {
  let awake = 0;
  let last = Date.now();
  let prev = progressKey();
  while (!done()) {
    const now = Date.now();
    const elapsed = now - last;
    last = now;
    const key = progressKey();
    const tick = hangTick(awake, elapsed, key !== prev, hangMs);
    prev = key;
    awake = tick.awakeMs;
    if (tick.hung) return false;
    park(50);
  }
  return true;
}

export function waitDone(ia: Int32Array, hangMs = HANG_MS): boolean {
  const ok = waitLoop(
    () => Atomics.load(ia, OFF.done) !== 0,
    () =>
      `${Atomics.load(ia, OFF.next)}:${Atomics.load(ia, OFF.remaining)}:${Atomics.load(ia, OFF.completed)}`,
    hangMs,
    (ms) => {
      try {
        Atomics.wait(ia, OFF.done, 0, ms);
      } catch {
        /* wasm import / non-isolated: spin until the next poll */
      }
    },
  );
  if (!ok) {
    Atomics.store(ia, OFF.die, 1);
    Atomics.store(ia, OFF.error, 1);
    return false;
  }
  return Atomics.load(ia, OFF.error) === 0;
}

/** Worlds handshake: progress is remaining / done / error changing. */
export function waitHandshake(ia: Int32Array, hangMs = HANG_MS): boolean {
  const ok = waitLoop(
    () => Atomics.load(ia, 1) !== 0,
    () => `${Atomics.load(ia, 0)}:${Atomics.load(ia, 1)}:${Atomics.load(ia, 2)}`,
    hangMs,
    (ms) => {
      try {
        Atomics.wait(ia, 1, 0, ms);
      } catch {
        /* spin */
      }
    },
  );
  return ok;
}

export function stealLoop(
  ia: Int32Array,
  score: (start: number, end: number) => Float32Array | number[],
  write: (i: number, v: number) => void,
): void {
  const chunk = Math.max(1, Atomics.load(ia, OFF.chunk) || CHUNK);
  const end = Atomics.load(ia, OFF.jobEnd);
  while (Atomics.load(ia, OFF.die) === 0) {
    const i = Atomics.add(ia, OFF.next, chunk);
    if (i >= end) break;
    const s = Math.min(i + chunk, end);
    const vals = score(i, s);
    for (let k = 0; k < s - i; k++) {
      write(i + k, Number(vals[k]));
      Atomics.add(ia, OFF.completed, 1);
    }
  }
  if (Atomics.sub(ia, OFF.remaining, 1) === 1) {
    Atomics.store(ia, OFF.done, 1);
    Atomics.notify(ia, OFF.done);
  }
}

/** Steal one unique leaf at a time. `scoreLeaf(i)` returns packed
 * `[nSeats, out0, v0, out1, v1, …]`. */
export function stealLoopLeaves(
  ia: Int32Array,
  scoreLeaf: (i: number) => Float32Array | number[],
  write: (i: number, v: number) => void,
): void {
  const end = Atomics.load(ia, OFF.jobEnd);
  while (Atomics.load(ia, OFF.die) === 0) {
    const i = Atomics.add(ia, OFF.next, 1);
    if (i >= end) break;
    const packed = scoreLeaf(i);
    const n = Number(packed[0]) | 0;
    for (let k = 0; k < n; k++) {
      write(Number(packed[1 + 2 * k]), Number(packed[2 + 2 * k]));
    }
    Atomics.add(ia, OFF.completed, 1);
  }
  if (Atomics.sub(ia, OFF.remaining, 1) === 1) {
    Atomics.store(ia, OFF.done, 1);
    Atomics.notify(ia, OFF.done);
  }
}

export function omPayloadStart(nJobs: number): number {
  const raw = HEADER_INTS * 4 + nJobs * 4 + nJobs;
  return raw + ((4 - (raw % 4)) % 4);
}

export function allocOmSab(nJobs: number): {
  sab: SharedArrayBuffer;
  ia: Int32Array;
  results: Float32Array;
  filled: Uint8Array;
  payload: Uint8Array;
  slot: number;
} {
  const start = omPayloadStart(nJobs);
  const slot = OM_SLOT;
  const sab = new SharedArrayBuffer(start + nJobs * slot);
  const ia = new Int32Array(sab, 0, HEADER_INTS);
  const results = new Float32Array(sab, HEADER_INTS * 4, nJobs);
  const filled = new Uint8Array(sab, HEADER_INTS * 4 + nJobs * 4, nJobs);
  const payload = new Uint8Array(sab, start, nJobs * slot);
  ia[OFF.nJobs] = nJobs;
  ia[OFF.chunk] = 1;
  return { sab, ia, results, filled, payload, slot };
}

export function writeOmSlot(
  payload: Uint8Array,
  slot: number,
  i: number,
  bytes: Uint8Array,
): boolean {
  if (i < 0 || 4 + bytes.length > slot) return false;
  const view = payload.subarray(i * slot, (i + 1) * slot);
  const len = bytes.length;
  view[0] = len & 255;
  view[1] = (len >>> 8) & 255;
  view[2] = (len >>> 16) & 255;
  view[3] = (len >>> 24) & 255;
  view.set(bytes, 4);
  return true;
}

export function readOmSlot(payload: Uint8Array, slot: number, i: number): Uint8Array | null {
  const view = payload.subarray(i * slot, (i + 1) * slot);
  const len = view[0]! | (view[1]! << 8) | (view[2]! << 16) | (view[3]! << 24);
  if (len <= 0 || 4 + len > slot) return null;
  return view.slice(4, 4 + len);
}

/** Steal one opponent-model world at a time. `scoreOm(i)` returns encoded mix bytes. */
export function stealLoopOm(
  ia: Int32Array,
  payload: Uint8Array,
  slot: number,
  scoreOm: (i: number) => Uint8Array | number[],
  write: (i: number, v: number) => void,
): void {
  const end = Atomics.load(ia, OFF.jobEnd);
  while (Atomics.load(ia, OFF.die) === 0) {
    const i = Atomics.add(ia, OFF.next, 1);
    if (i >= end) break;
    const bytes = scoreOm(i);
    const u8 = bytes instanceof Uint8Array ? bytes : Uint8Array.from(bytes);
    if (!writeOmSlot(payload, slot, i, u8)) {
      Atomics.store(ia, OFF.error, 1);
      Atomics.store(ia, OFF.die, 1);
      break;
    }
    write(i, 1);
    Atomics.add(ia, OFF.completed, 1);
  }
  if (Atomics.sub(ia, OFF.remaining, 1) === 1) {
    Atomics.store(ia, OFF.done, 1);
    Atomics.notify(ia, OFF.done);
  }
}
