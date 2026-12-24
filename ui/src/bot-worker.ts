import init, {
  Game,
  parTakeBatchStats,
  setParHooks,
  setSearchPar,
  setSearchSkipTop2,
  setSearchTop2,
  strongestOpts,
} from "../pkg/kestrel_wasm.js";
import SearchHelper from "./search-helper.ts?worker";
import {
  allocSab,
  BATCH_TIMEOUT_MS,
  CHUNK,
  LEAF_BATCH_TIMEOUT_MS,
  helperCount,
  waitDone,
  OFF,
  top2Guard,
  top2GuardState,
  TOP2_GUARD_OFF_LOG,
  TOP2_GUARD_RETRY_LOG,
  type Top2GuardState,
} from "./par.ts";

type BotRequest = {
  id: number;
  kind:
    | "plan"
    | "mulligan"
    | "shutdown"
    | "kill-helper"
    | "status"
    | "top2-guard-inject"
    | "top2-guard-reset";
  snapshot?: string;
  policy?: string;
  player?: number;
  seed?: number;
  deckInfo?: "open" | "closed";
  helpers?: number;
  large?: boolean;
  top2?: boolean;
  top2Off?: boolean;
  forceOff?: boolean;
  blockHelpers?: boolean;
  hangWorlds?: boolean;
  failWorlds?: boolean;
  ms?: number;
};

type BotResponse =
  | { id: number; ok: true; kind: "plan"; plan: string; decision: string }
  | { id: number; ok: true; kind: "mulligan"; mask: number }
  | {
      id: number;
      ok: true;
      kind: "status";
      isolated: boolean;
      helpers: number;
      mode: string;
      opts: string;
      failCount: number;
      banned: boolean;
      batches: number;
      medianBatch: number;
      decisions: number;
      leafJobs: number;
      leafMedian: number;
    }
  | { id: number; ok: true; kind: "killed" }
  | { id: number; ok: true; kind: "injected" }
  | { id: number; ok: true; kind: "reset" }
  | { id: number; ok: false; error: string };

type HelperWorker = Worker & { _dead?: boolean };

let wasmReady: Promise<WebAssembly.Module> | null = null;
let compiled: WebAssembly.Module | null = null;
let helpers: HelperWorker[] = [];
let mode: "par" | "inline" = "inline";
let logged = false;
let large = false;
let top2 = false;
let hooksOn = false;
let queue: Promise<void> = Promise.resolve();
let lastWait: (() => Float32Array | null) | null = null;
let stealNext: (() => number) | null = null;
let writeResult: ((i: number, v: number) => void) | null = null;
let failCount = 0;
let poolBanned = false;
let testHangWorlds = false;
let testFailWorlds = false;
let accBatchCounts: number[] = [];
let accBatchSizes: number[] = [];
let accLeafSizes: number[] = [];
let lastRanOpts = "";
let guard: Top2GuardState = top2GuardState();

const workerScope = self as unknown as {
  onmessage: ((ev: MessageEvent<BotRequest>) => void) | null;
  postMessage: (msg: BotResponse) => void;
  crossOriginIsolated: boolean;
};

function enqueue<T>(fn: () => Promise<T>): Promise<T> {
  const run = queue.then(fn, fn);
  queue = run.then(
    () => undefined,
    () => undefined,
  );
  return run;
}

async function compileWasm(): Promise<WebAssembly.Module> {
  if (!wasmReady) {
    wasmReady = (async () => {
      const wasmUrl = new URL("../pkg/kestrel_wasm_bg.wasm", import.meta.url);
      const resp = await fetch(wasmUrl);
      const mod = await WebAssembly.compileStreaming(resp);
      await init({ module_or_path: mod });
      compiled = mod;
      return mod;
    })();
  }
  return wasmReady;
}

function logMode(h: number, opts: string): void {
  if (logged) return;
  logged = true;
  console.info(`kestrel search: mode=${mode} helpers=${h} opts=${opts}`);
}

function terminateHelpers(): void {
  for (const w of helpers) {
    try {
      w.terminate();
    } catch {
      /* already dead */
    }
  }
  helpers = [];
  mode = "inline";
  setSearchPar(0, large, false);
  setSearchTop2(top2);
}

function failPool(reason: string): void {
  console.info("kestrel search: pool failed", reason);
  terminateHelpers();
  failCount += 1;
  if (failCount >= 2) {
    poolBanned = true;
  }
}

function median(xs: number[]): number {
  if (!xs.length) return 0;
  const s = [...xs].sort((a, b) => a - b);
  const m = Math.floor(s.length / 2);
  return s.length % 2 ? s[m]! : (s[m - 1]! + s[m]!) / 2;
}

function recordPlanStats(): void {
  try {
    const raw = parTakeBatchStats();
    const s = JSON.parse(raw) as { batches?: number; sizes?: number[]; leafSizes?: number[] };
    accBatchCounts.push(s.batches ?? 0);
    if (Array.isArray(s.sizes)) accBatchSizes.push(...s.sizes);
    if (Array.isArray(s.leafSizes)) accLeafSizes.push(...s.leafSizes);
  } catch {
    /* stats are best-effort */
  }
}

async function waitHelper(
  w: Worker,
  type: string,
  ms: number,
): Promise<{ ok: boolean; isolated?: boolean; error?: string }> {
  return new Promise((resolve) => {
    const t = setTimeout(() => resolve({ ok: false, error: "timeout" }), ms);
    const onMsg = (ev: MessageEvent<{ type?: string; isolated?: boolean; error?: string }>) => {
      if (ev.data?.type === type) {
        clearTimeout(t);
        w.removeEventListener("message", onMsg);
        resolve({ ok: true, isolated: ev.data.isolated });
      }
      if (ev.data?.type === "error") {
        clearTimeout(t);
        w.removeEventListener("message", onMsg);
        resolve({ ok: false, error: ev.data.error });
      }
    };
    w.addEventListener("message", onMsg);
  });
}

function installHooks(): void {
  if (hooksOn) return;
  hooksOn = true;
  setParHooks(
    (bytes: Uint8Array) => sendWorlds(bytes),
    (jobs: Uint8Array, n: number, spec?: string) => {
      lastWait = startBatch(jobs, Number(n), spec);
      return true;
    },
    () => (lastWait ? lastWait() : null),
    () => (stealNext ? stealNext() : -1),
    (i: number, v: number) => {
      if (writeResult) writeResult(Number(i), Number(v));
    },
  );
}

function sendWorlds(bytes: Uint8Array): boolean {
  const live = helpers.filter((h) => !h._dead);
  if (live.length === 0) {
    failPool("no helpers for worlds");
    return false;
  }
  const handshake = new SharedArrayBuffer(12);
  const ia = new Int32Array(handshake);
  Atomics.store(ia, 0, live.length);
  Atomics.store(ia, 1, 0);
  Atomics.store(ia, 2, 0);
  const src = bytes instanceof Uint8Array ? bytes : new Uint8Array(bytes);
  const copySrc = src.slice();
  for (let i = 0; i < live.length; i++) {
    const w = live[i]!;
    try {
      const copy = copySrc.slice().buffer;
      w.postMessage(
        {
          type: "worlds",
          bytes: copy,
          handshake,
          hang: testHangWorlds && i === 0,
          fail: testFailWorlds && i === 0,
        },
        [copy],
      );
    } catch (e) {
      console.info("kestrel search: worlds postMessage failed", String(e));
      failPool("worlds postMessage");
      return false;
    }
  }
  const t0 = Date.now();
  while (Atomics.load(ia, 1) === 0) {
    const left = BATCH_TIMEOUT_MS - (Date.now() - t0);
    if (left <= 0) {
      failPool("worlds handshake timeout");
      return false;
    }
    try {
      Atomics.wait(ia, 1, 0, Math.min(left, 50));
    } catch {
      /* spin */
    }
  }
  if (Atomics.load(ia, 2) !== 0 || Atomics.load(ia, 0) !== 0) {
    failPool("worlds handshake error");
    return false;
  }
  return true;
}

function startBatch(jobs: Uint8Array, n: number, specRaw?: string): () => Float32Array | null {
  const live = helpers.filter((h) => !h._dead);
  if (live.length === 0 || n <= 0) {
    if (live.length === 0) {
      failPool("no helpers for jobs");
    }
    return () => null;
  }
  let spec: { kind?: string; n?: number; steal?: number; chunk?: number; timeout?: number } = {};
  if (typeof specRaw === "string" && specRaw.length) {
    try {
      spec = JSON.parse(specRaw) as typeof spec;
    } catch {
      spec = {};
    }
  }
  const nResults = spec.n ?? n;
  const nSteal = spec.steal ?? nResults;
  const leaf = spec.kind === "leaf";
  const chunk = spec.chunk ?? (leaf ? 1 : CHUNK);
  const timeout = spec.timeout ?? (leaf ? LEAF_BATCH_TIMEOUT_MS : BATCH_TIMEOUT_MS);
  const { sab, ia, results, filled } = allocSab(nResults);
  Atomics.store(ia, OFF.next, 0);
  Atomics.store(ia, OFF.jobStart, 0);
  Atomics.store(ia, OFF.jobEnd, nSteal);
  Atomics.store(ia, OFF.remaining, live.length + 1);
  Atomics.store(ia, OFF.done, 0);
  Atomics.store(ia, OFF.error, 0);
  Atomics.store(ia, OFF.die, 0);
  Atomics.store(ia, OFF.chunk, chunk);
  Atomics.store(ia, OFF.nJobs, nResults);
  stealNext = () => {
    const i = Atomics.add(ia, OFF.next, chunk);
    return i >= nSteal ? -1 : i;
  };
  writeResult = (i, v) => {
    results[i] = v;
    filled[i] = 1;
  };
  const jobU8 = jobs instanceof Uint8Array ? jobs : new Uint8Array(jobs);
  for (const w of live) {
    try {
      const buf = jobU8.slice().buffer;
      w.postMessage({ type: "jobs", sab, jobs: buf }, [buf]);
    } catch (e) {
      console.info("kestrel search: jobs postMessage failed", String(e));
      failPool("jobs postMessage");
      stealNext = null;
      writeResult = null;
      return () => null;
    }
  }
  return () => {
    if (Atomics.sub(ia, OFF.remaining, 1) === 1) {
      Atomics.store(ia, OFF.done, 1);
      Atomics.notify(ia, OFF.done);
    }
    const ok = waitDone(ia, timeout);
    stealNext = null;
    writeResult = null;
    if (!ok) {
      failPool("batch timeout or error");
      return null;
    }
    for (let i = 0; i < nResults; i++) {
      if (!filled[i]) {
        failPool("incomplete batch");
        return null;
      }
    }
    return results.slice();
  };
}

async function ensureHelpers(want: number, block: boolean): Promise<number> {
  if (
    poolBanned ||
    block ||
    want <= 0 ||
    !workerScope.crossOriginIsolated ||
    typeof SharedArrayBuffer === "undefined"
  ) {
    if (helpers.length) {
      terminateHelpers();
      accBatchCounts = [];
      accBatchSizes = [];
      accLeafSizes = [];
    } else {
      terminateHelpers();
    }
    mode = "inline";
    setSearchPar(0, large, false);
    setSearchTop2(top2);
    return 0;
  }
  if (helpers.length === want && helpers.every((h) => !h._dead)) {
    setSearchPar(want, large, true);
    setSearchTop2(top2);
    installHooks();
    mode = "par";
    return want;
  }
  terminateHelpers();
  hooksOn = false;
  accBatchCounts = [];
  accBatchSizes = [];
  accLeafSizes = [];
  const mod = compiled ?? (await compileWasm());
  const started: HelperWorker[] = [];
  for (let i = 0; i < want; i++) {
    const w = new SearchHelper() as HelperWorker;
    w.onerror = () => {
      w._dead = true;
    };
    w.addEventListener("message", (ev: MessageEvent<{ type?: string; error?: string }>) => {
      if (ev.data?.type === "error") {
        console.info("kestrel search: helper error", ev.data.error);
      }
    });
    const readyP = waitHelper(w, "ready", 20_000);
    w.postMessage({ type: "init", module: mod });
    const ready = await readyP;
    if (!ready.ok || ready.isolated === false) {
      console.info(
        "kestrel search: helper start failed",
        ready.error ?? (ready.isolated === false ? "not isolated" : "unknown"),
      );
      w.terminate();
      for (const x of started) x.terminate();
      failPool("helper start failed");
      return 0;
    }
    started.push(w);
  }
  helpers = started;
  mode = "par";
  setSearchPar(want, large, true);
  setSearchTop2(top2);
  installHooks();
  return want;
}

workerScope.onmessage = (ev: MessageEvent<BotRequest>) => {
  const req = ev.data;
  if (req.kind === "shutdown") {
    terminateHelpers();
    workerScope.postMessage({ id: req.id, ok: true, kind: "killed" });
    return;
  }
  if (req.kind === "kill-helper") {
    const w = helpers.pop();
    if (w) {
      w._dead = true;
      w.terminate();
    }
    workerScope.postMessage({ id: req.id, ok: true, kind: "killed" });
    return;
  }
  void enqueue(async () => {
    try {
      await compileWasm();
      if (req.kind === "top2-guard-reset") {
        guard = top2GuardState();
        workerScope.postMessage({ id: req.id, ok: true, kind: "reset" });
        return;
      }
      if (req.kind === "top2-guard-inject") {
        const r = top2Guard(guard, { usedTop2: true, ms: Number(req.ms) || 0 });
        guard = r.state;
        if (r.event === "off") console.info(TOP2_GUARD_OFF_LOG);
        if (r.event === "retry") console.info(TOP2_GUARD_RETRY_LOG);
        workerScope.postMessage({ id: req.id, ok: true, kind: "injected" });
        return;
      }
      if (req.kind === "status") {
        workerScope.postMessage({
          id: req.id,
          ok: true,
          kind: "status",
          isolated: !!workerScope.crossOriginIsolated,
          helpers: helpers.length,
          mode,
          opts: lastRanOpts || strongestOpts(),
          failCount,
          banned: poolBanned,
          batches: accBatchCounts.reduce((a, b) => a + b, 0),
          medianBatch: median(accBatchSizes),
          decisions: accBatchCounts.length,
          leafJobs: accLeafSizes.reduce((a, b) => a + b, 0),
          leafMedian: median(accLeafSizes),
        });
        return;
      }
      large = !!req.large;
      top2 = !!req.top2;
      const top2Off = !!req.top2Off;
      setSearchTop2(top2);
      testHangWorlds = !!req.hangWorlds;
      testFailWorlds = !!req.failWorlds;
      const flagsOff = !!req.forceOff;
      const block = !!req.blockHelpers;
      const want = flagsOff || block ? 0 : helperCount(navigator.hardwareConcurrency, req.helpers);
      const h = await ensureHelpers(want, block || flagsOff);
      const skipTop2 = top2Off || (!top2 && !top2Guard(guard).useTop2);
      setSearchSkipTop2(skipTop2);
      const opts = strongestOpts();
      if (req.kind === "plan") {
        logMode(h, opts);
      }
      if (
        req.snapshot == null ||
        req.policy == null ||
        req.player == null ||
        req.seed == null ||
        req.deckInfo == null
      ) {
        throw new Error("missing bot fields");
      }
      const game = Game.fromSnapshot(req.snapshot);
      game.setDeckInfo(req.deckInfo);
      try {
        if (req.kind === "mulligan") {
          const mask = game.botMulligan(req.policy, req.player, req.seed);
          workerScope.postMessage({ id: req.id, ok: true, kind: "mulligan", mask });
        } else {
          const t0 = performance.now();
          const plan = game.botPlan(req.policy, req.player, req.seed);
          const elapsed = performance.now() - t0;
          const decision = game.lastSearchDecision();
          lastRanOpts = opts;
          recordPlanStats();
          if (req.policy === "strongest" && !top2 && !top2Off) {
            const usedTop2 = opts.includes("top2=");
            const r = top2Guard(guard, { usedTop2, ms: elapsed });
            guard = r.state;
            if (r.event === "off") console.info(TOP2_GUARD_OFF_LOG);
            if (r.event === "retry") console.info(TOP2_GUARD_RETRY_LOG);
          }
          workerScope.postMessage({ id: req.id, ok: true, kind: "plan", plan, decision });
        }
      } finally {
        game.free();
      }
    } catch (e) {
      workerScope.postMessage({
        id: req.id,
        ok: false,
        error: e instanceof Error ? e.message : String(e),
      });
    }
  });
};
