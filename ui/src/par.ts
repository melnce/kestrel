/** SharedArrayBuffer protocol for helper pair-scoring. Coordinator only. */

export const CHUNK = 8;
/** Leaf searches steal one unique (world, plan, plan) at a time. */
export const LEAF_CHUNK = 1;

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
  forceOff: boolean;
  blockHelpers: boolean;
} {
  const q = new URLSearchParams(search.startsWith("?") ? search.slice(1) : search);
  const helpersRaw = q.get("helpers");
  const helpers = helpersRaw != null ? Number(helpersRaw) : undefined;
  const top2Raw = q.get("top2");
  return {
    helpers: helpers != null && Number.isFinite(helpers) ? helpers : undefined,
    large: q.get("bigsearch") === "1" || q.get("bigsearch") === "true",
    top2: top2Raw === "1" || top2Raw === "true",
    top2Off: top2Raw === "0" || top2Raw === "false",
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
