/** SharedArrayBuffer protocol for helper pair-scoring. Coordinator only. */

export const CHUNK = 8;
/** Leaf searches steal one unique (world, plan, plan) at a time. */
export const LEAF_CHUNK = 1;
/** Cap for one batch. Large 4-helper decisions were ~2.0s median on 4 cores; a
 * single fused neighbour/climb batch is well under that. 2500ms sits in the
 * 2–3s band the review asked for. */
export const BATCH_TIMEOUT_MS = 2_500;
/** Next-round leaf jobs are 10–50 ms each; a 5×5×3 batch is hundreds of
 * searches. 20s sits above a one-core worst case without hanging forever. */
export const LEAF_BATCH_TIMEOUT_MS = 20_000;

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
  forceOff: boolean;
  blockHelpers: boolean;
} {
  const q = new URLSearchParams(search.startsWith("?") ? search.slice(1) : search);
  const helpersRaw = q.get("helpers");
  const helpers = helpersRaw != null ? Number(helpersRaw) : undefined;
  return {
    helpers: helpers != null && Number.isFinite(helpers) ? helpers : undefined,
    large: q.get("bigsearch") === "1" || q.get("bigsearch") === "true",
    top2: q.get("top2") === "1" || q.get("top2") === "true",
    forceOff: q.get("par") === "0" || q.get("par") === "off",
    blockHelpers: q.get("par") === "block",
  };
}

export function allocSab(nJobs: number): { sab: SharedArrayBuffer; ia: Int32Array; results: Float32Array; filled: Uint8Array } {
  const raw = HEADER_INTS * 4 + nJobs * 4 + nJobs;
  const sab = new SharedArrayBuffer(raw + ((4 - (raw % 4)) % 4));
  const ia = new Int32Array(sab, 0, HEADER_INTS);
  const results = new Float32Array(sab, HEADER_INTS * 4, nJobs);
  const filled = new Uint8Array(sab, HEADER_INTS * 4 + nJobs * 4, nJobs);
  ia[OFF.nJobs] = nJobs;
  ia[OFF.chunk] = CHUNK;
  return { sab, ia, results, filled };
}

export function waitDone(ia: Int32Array, timeoutMs = BATCH_TIMEOUT_MS): boolean {
  const t0 = Date.now();
  while (Atomics.load(ia, OFF.done) === 0) {
    const left = timeoutMs - (Date.now() - t0);
    if (left <= 0) {
      Atomics.store(ia, OFF.die, 1);
      Atomics.store(ia, OFF.error, 1);
      return false;
    }
    try {
      Atomics.wait(ia, OFF.done, 0, Math.min(left, 50));
    } catch {
      /* wasm import / non-isolated: spin until the next poll */
    }
  }
  return Atomics.load(ia, OFF.error) === 0;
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
  }
  if (Atomics.sub(ia, OFF.remaining, 1) === 1) {
    Atomics.store(ia, OFF.done, 1);
    Atomics.notify(ia, OFF.done);
  }
}
