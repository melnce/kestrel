import init, {
  Game,
  parTakeBatchStats,
  setParHooks,
  setSearchLean,
  setSearchOmown,
  setSearchOppm,
  setSearchPar,
  setSearchSkipTop2,
  setSearchTop2,
  strongestOpts,
} from "../pkg/kestrel_wasm.js";
import SearchHelper from "./search-helper.ts?worker";
import {
  allocOmSab,
  allocSab,
  CHUNK,
  HANG_MS,
  HELPER_START_MS,
  hangTick,
  helperCount,
  OFF,
  readOmSlot,
  waitDone,
  waitHandshake,
} from "./par.ts";

type BotRequest = {
  id: number;
  kind: "plan" | "mulligan" | "shutdown" | "kill-helper" | "status";
  snapshot?: string;
  policy?: string;
  player?: number;
  seed?: number;
  deckInfo?: "open" | "closed";
  helpers?: number;
  large?: boolean;
  top2?: boolean;
  top2Off?: boolean;
  oppm?: number;
  omown?: number;
  lean?: number;
  forceOff?: boolean;
  blockHelpers?: boolean;
  hangWorlds?: boolean;
  failWorlds?: boolean;
  hangOm?: boolean;
  failOm?: boolean;
  hangMs?: number;
};

export type SearchPlanEntry = {
  round: number;
  ms: number;
  mode: "par" | "inline";
  helpers: number;
  top2: boolean;
  failCount: number;
};

type BotResponse =
  | {
      id: number;
      ok: true;
      kind: "plan";
      plan: string;
      decision: string;
      search: SearchPlanEntry;
    }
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
      omJobs: number;
      omMs: number;
      maxJobs: number;
      maxIntern: number;
      maxJobsBytes: number;
      maxWorldsBytes: number;
      maxLeafJobs: number;
      maxLeafBytes: number;
      maxOmJobs: number;
      maxOmBytes: number;
      maxOmSlot: number;
    }
  | { id: number; ok: true; kind: "killed" }
  | { id: number; ok: false; error: string };

type HelperWorker = Worker & { _dead?: boolean };

let wasmReady: Promise<WebAssembly.Module> | null = null;
let compiled: WebAssembly.Module | null = null;
let helpers: HelperWorker[] = [];
let mode: "par" | "inline" = "inline";
let logged = false;
let large = false;
let top2 = false;
let oppm = -1;
let omown = -1;
let lean = -1;
let hooksOn = false;
let queue: Promise<void> = Promise.resolve();
let lastWait: (() => Float32Array | null) | null = null;
let stealNext: (() => number) | null = null;
let writeResult: ((i: number, v: number) => void) | null = null;
let failCount = 0;
let inlineLeft = 0;
let testHangWorlds = false;
let testFailWorlds = false;
let testHangOm = false;
let testFailOm = false;
let hangMs = HANG_MS;
let omSlots: (Uint8Array | null)[] = [];
let omPayload: Uint8Array | null = null;
let omSlotSize = 0;
let accBatchCounts: number[] = [];
let accBatchSizes: number[] = [];
let accLeafSizes: number[] = [];
let accOmJobs = 0;
let accOmMs = 0;
let accMaxJobs = 0;
let accMaxIntern = 0;
let accMaxJobsBytes = 0;
let accMaxWorldsBytes = 0;
let accMaxLeafJobs = 0;
let accMaxLeafBytes = 0;
let accMaxOmJobs = 0;
let accMaxOmBytes = 0;
let accMaxOmSlot = 0;
let lastRanOpts = "";

const POOL_RETRY_INLINE = 5;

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
  setSearchOppm(oppm);
  setSearchOmown(omown);
  setSearchLean(lean);
}

function failPool(reason: string): void {
  console.info("kestrel search: pool failed", reason);
  terminateHelpers();
  failCount += 1;
  if (failCount >= 2) {
    inlineLeft = POOL_RETRY_INLINE;
  }
}

function notePoolSuccess(): void {
  failCount = 0;
  inlineLeft = 0;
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
    const s = JSON.parse(raw) as {
      batches?: number;
      sizes?: number[];
      leafSizes?: number[];
      omJobs?: number;
      omMs?: number;
      maxJobs?: number;
      maxIntern?: number;
      maxJobsBytes?: number;
      maxWorldsBytes?: number;
      maxLeafJobs?: number;
      maxLeafBytes?: number;
      maxOmJobs?: number;
      maxOmBytes?: number;
      maxOmSlot?: number;
    };
    accBatchCounts.push(s.batches ?? 0);
    if (Array.isArray(s.sizes)) accBatchSizes.push(...s.sizes);
    if (Array.isArray(s.leafSizes)) accLeafSizes.push(...s.leafSizes);
    accOmJobs += s.omJobs ?? 0;
    accOmMs += s.omMs ?? 0;
    accMaxJobs = Math.max(accMaxJobs, s.maxJobs ?? 0);
    accMaxIntern = Math.max(accMaxIntern, s.maxIntern ?? 0);
    accMaxJobsBytes = Math.max(accMaxJobsBytes, s.maxJobsBytes ?? 0);
    accMaxWorldsBytes = Math.max(accMaxWorldsBytes, s.maxWorldsBytes ?? 0);
    accMaxLeafJobs = Math.max(accMaxLeafJobs, s.maxLeafJobs ?? 0);
    accMaxLeafBytes = Math.max(accMaxLeafBytes, s.maxLeafBytes ?? 0);
    accMaxOmJobs = Math.max(accMaxOmJobs, s.maxOmJobs ?? 0);
    accMaxOmBytes = Math.max(accMaxOmBytes, s.maxOmBytes ?? 0);
    accMaxOmSlot = Math.max(accMaxOmSlot, s.maxOmSlot ?? 0);
  } catch {
    /* stats are best-effort */
  }
}

async function waitHelper(
  w: Worker,
  type: string,
  limitMs: number,
): Promise<{ ok: boolean; isolated?: boolean; error?: string }> {
  return new Promise((resolve) => {
    let awake = 0;
    let last = Date.now();
    let settled = false;
    const finish = (v: { ok: boolean; isolated?: boolean; error?: string }) => {
      if (settled) return;
      settled = true;
      w.removeEventListener("message", onMsg);
      resolve(v);
    };
    const onMsg = (ev: MessageEvent<{ type?: string; isolated?: boolean; error?: string }>) => {
      if (ev.data?.type === type) {
        finish({ ok: true, isolated: ev.data.isolated });
      }
      if (ev.data?.type === "error") {
        finish({ ok: false, error: ev.data.error });
      }
    };
    w.addEventListener("message", onMsg);
    const tick = () => {
      if (settled) return;
      const now = Date.now();
      const elapsed = now - last;
      last = now;
      const t = hangTick(awake, elapsed, false, limitMs);
      awake = t.awakeMs;
      if (t.hung) {
        finish({ ok: false, error: "timeout" });
        return;
      }
      setTimeout(tick, 50);
    };
    setTimeout(tick, 50);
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
    (i: number, bytes?: Uint8Array) => {
      const idx = Number(i);
      if (bytes && bytes.length) {
        omSlots[idx] = bytes instanceof Uint8Array ? bytes : new Uint8Array(bytes);
        return null;
      }
      return omSlots[idx] ?? null;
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
  if (!waitHandshake(ia, hangMs)) {
    failPool("worlds handshake timeout");
    return false;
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
  let spec: { kind?: string; n?: number; steal?: number; chunk?: number } = {};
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
  const om = spec.kind === "om";
  const chunk = spec.chunk ?? (leaf || om ? 1 : CHUNK);
  omSlots = om ? new Array(nResults).fill(null) : [];
  omPayload = null;
  omSlotSize = 0;
  const alloc = om ? allocOmSab(nResults) : { ...allocSab(nResults), payload: null, slot: 0 };
  const { sab, ia, results, filled } = alloc;
  if (om) {
    omPayload = alloc.payload;
    omSlotSize = alloc.slot;
  }
  Atomics.store(ia, OFF.next, 0);
  Atomics.store(ia, OFF.jobStart, 0);
  Atomics.store(ia, OFF.jobEnd, nSteal);
  Atomics.store(ia, OFF.remaining, live.length + 1);
  Atomics.store(ia, OFF.done, 0);
  Atomics.store(ia, OFF.error, 0);
  Atomics.store(ia, OFF.die, 0);
  Atomics.store(ia, OFF.chunk, chunk);
  Atomics.store(ia, OFF.nJobs, nResults);
  Atomics.store(ia, OFF.completed, 0);
  stealNext = () => {
    const i = Atomics.add(ia, OFF.next, chunk);
    return i >= nSteal ? -1 : i;
  };
  writeResult = (i, v) => {
    results[i] = v;
    filled[i] = 1;
    Atomics.add(ia, OFF.completed, 1);
  };
  const jobU8 = jobs instanceof Uint8Array ? jobs : new Uint8Array(jobs);
  for (let hi = 0; hi < live.length; hi++) {
    const w = live[hi]!;
    try {
      const buf = jobU8.slice().buffer;
      w.postMessage(
        {
          type: "jobs",
          sab,
          jobs: buf,
          hang: om && testHangOm && hi === 0,
          fail: om && testFailOm && hi === 0,
        },
        [buf],
      );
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
    const ok = waitDone(ia, hangMs);
    stealNext = null;
    writeResult = null;
    if (!ok) {
      failPool("batch timeout or error");
      omPayload = null;
      return null;
    }
    for (let i = 0; i < nResults; i++) {
      if (!filled[i]) {
        failPool("incomplete batch");
        omPayload = null;
        return null;
      }
    }
    if (om && omPayload) {
      for (let i = 0; i < nResults; i++) {
        const fromSab = readOmSlot(omPayload, omSlotSize, i);
        if (fromSab && fromSab.length) omSlots[i] = fromSab;
      }
    }
    omPayload = null;
    return results.slice();
  };
}

async function ensureHelpers(want: number, block: boolean, consumeInline: boolean): Promise<number> {
  const skipPool = (consumeInline && inlineLeft > 0) || block;
  if (skipPool) {
    if (consumeInline && inlineLeft > 0) inlineLeft -= 1;
  }
  if (
    skipPool ||
    want <= 0 ||
    !workerScope.crossOriginIsolated ||
    typeof SharedArrayBuffer === "undefined"
  ) {
    if (helpers.length) {
      accBatchCounts = [];
      accBatchSizes = [];
      accLeafSizes = [];
      accOmJobs = 0;
      accOmMs = 0;
    }
    terminateHelpers();
    mode = "inline";
    setSearchPar(0, large, false);
    setSearchTop2(top2);
    setSearchOppm(oppm);
    setSearchOmown(omown);
    setSearchLean(lean);
    return 0;
  }
  if (helpers.length === want && helpers.every((h) => !h._dead)) {
    setSearchPar(want, large, true);
    setSearchTop2(top2);
    setSearchOppm(oppm);
    setSearchOmown(omown);
    setSearchLean(lean);
    installHooks();
    mode = "par";
    return want;
  }
  terminateHelpers();
  hooksOn = false;
  accBatchCounts = [];
  accBatchSizes = [];
  accLeafSizes = [];
  accOmJobs = 0;
  accOmMs = 0;
  const mod = compiled ?? (await compileWasm());
  const pending: Promise<{ w: HelperWorker; ready: { ok: boolean; isolated?: boolean; error?: string } }>[] =
    [];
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
    const readyP = waitHelper(w, "ready", HELPER_START_MS);
    w.postMessage({ type: "init", module: mod });
    pending.push(readyP.then((ready) => ({ w, ready })));
  }
  const results = await Promise.all(pending);
  const failed = results.find((r) => !r.ready.ok || r.ready.isolated === false);
  if (failed) {
    console.info(
      "kestrel search: helper start failed",
      failed.ready.error ?? (failed.ready.isolated === false ? "not isolated" : "unknown"),
    );
    for (const r of results) {
      try {
        r.w.terminate();
      } catch {
        /* already dead */
      }
    }
    failPool("helper start failed");
    return 0;
  }
  helpers = results.map((r) => r.w);
  mode = "par";
  setSearchPar(want, large, true);
  setSearchTop2(top2);
  setSearchOppm(oppm);
  setSearchOmown(omown);
  setSearchLean(lean);
  installHooks();
  return want;
}

function viewRound(game: InstanceType<typeof Game>, player: number): number {
  try {
    const v = JSON.parse(game.view(player)) as { round?: number };
    return typeof v.round === "number" && Number.isFinite(v.round) ? v.round : 0;
  } catch {
    return 0;
  }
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
          banned: inlineLeft > 0,
          batches: accBatchCounts.reduce((a, b) => a + b, 0),
          medianBatch: median(accBatchSizes),
          decisions: accBatchCounts.length,
          leafJobs: accLeafSizes.reduce((a, b) => a + b, 0),
          leafMedian: median(accLeafSizes),
          omJobs: accOmJobs,
          omMs: accOmMs,
          maxJobs: accMaxJobs,
          maxIntern: accMaxIntern,
          maxJobsBytes: accMaxJobsBytes,
          maxWorldsBytes: accMaxWorldsBytes,
          maxLeafJobs: accMaxLeafJobs,
          maxLeafBytes: accMaxLeafBytes,
          maxOmJobs: accMaxOmJobs,
          maxOmBytes: accMaxOmBytes,
          maxOmSlot: accMaxOmSlot,
        });
        return;
      }
      large = !!req.large;
      top2 = !!req.top2;
      const top2Off = !!req.top2Off;
      oppm =
        typeof req.oppm === "number" && Number.isFinite(req.oppm) && req.oppm >= 0 && req.oppm <= 100
          ? Math.floor(req.oppm)
          : -1;
      omown =
        typeof req.omown === "number" && Number.isFinite(req.omown) && (req.omown === 0 || req.omown === 1)
          ? req.omown
          : -1;
      lean =
        typeof req.lean === "number" && Number.isFinite(req.lean) && (req.lean === 0 || req.lean === 1)
          ? req.lean
          : -1;
      setSearchTop2(top2);
      setSearchOppm(oppm);
      setSearchOmown(omown);
      setSearchLean(lean);
      testHangWorlds = !!req.hangWorlds;
      testFailWorlds = !!req.failWorlds;
      testHangOm = !!req.hangOm;
      testFailOm = !!req.failOm;
      hangMs =
        typeof req.hangMs === "number" && Number.isFinite(req.hangMs) && req.hangMs > 0
          ? req.hangMs
          : HANG_MS;
      const flagsOff = !!req.forceOff;
      const block = !!req.blockHelpers;
      const want = flagsOff || block ? 0 : helperCount(navigator.hardwareConcurrency, req.helpers);
      const h = await ensureHelpers(want, block || flagsOff, req.kind === "plan");
      setSearchSkipTop2(top2Off);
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
          const round = viewRound(game, req.player);
          const t0 = performance.now();
          const plan = game.botPlan(req.policy, req.player, req.seed);
          const elapsed = performance.now() - t0;
          const decision = game.lastSearchDecision();
          lastRanOpts = opts;
          recordPlanStats();
          if (mode === "par") notePoolSuccess();
          const search: SearchPlanEntry = {
            round,
            ms: Math.round(elapsed),
            mode,
            helpers: helpers.length,
            top2: opts.includes("top2="),
            failCount,
          };
          workerScope.postMessage({ id: req.id, ok: true, kind: "plan", plan, decision, search });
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
