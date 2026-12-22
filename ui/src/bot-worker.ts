import init, { Game, setParHooks, setSearchPar, strongestOpts } from "../pkg/kestrel_wasm.js";
import SearchHelper from "./search-helper.ts?worker";
import { allocSab, helperCount, waitDone, OFF } from "./par.ts";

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
  forceOff?: boolean;
  blockHelpers?: boolean;
};

type BotResponse =
  | { id: number; ok: true; kind: "plan"; plan: string }
  | { id: number; ok: true; kind: "mulligan"; mask: number }
  | {
      id: number;
      ok: true;
      kind: "status";
      isolated: boolean;
      helpers: number;
      mode: string;
      opts: string;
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
let hooksOn = false;
let queue: Promise<void> = Promise.resolve();
let lastWait: (() => Float32Array | null) | null = null;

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
    (bytes: Uint8Array) => {
      if (!sendWorlds(bytes)) {
        mode = "inline";
        setSearchPar(0, large, false);
        throw new Error("par worlds handshake failed");
      }
    },
    (jobs: Uint8Array, coordN: number, n: number) => {
      lastWait = startBatch(jobs, Number(coordN), Number(n));
    },
    () => (lastWait ? lastWait() : null),
  );
}

function sendWorlds(bytes: Uint8Array): boolean {
  const live = helpers.filter((h) => !h._dead);
  if (live.length === 0) return false;
  const handshake = new SharedArrayBuffer(8);
  const ia = new Int32Array(handshake);
  Atomics.store(ia, 0, live.length);
  Atomics.store(ia, 1, 0);
  const src = bytes instanceof Uint8Array ? bytes : new Uint8Array(bytes);
  const copySrc = src.slice();
  for (const w of live) {
    try {
      const copy = copySrc.slice().buffer;
      w.postMessage({ type: "worlds", bytes: copy, handshake }, [copy]);
    } catch (e) {
      console.info("kestrel search: worlds postMessage failed", String(e));
      return false;
    }
  }
  const t0 = Date.now();
  while (Atomics.load(ia, 1) === 0) {
    const left = 8_000 - (Date.now() - t0);
    if (left <= 0) {
      console.info("kestrel search: worlds handshake timeout");
      return false;
    }
    try {
      Atomics.wait(ia, 1, 0, Math.min(left, 50));
    } catch {
      /* spin */
    }
  }
  return Atomics.load(ia, 0) === 0;
}

function startBatch(jobs: Uint8Array, coordN: number, n: number): () => Float32Array | null {
  const live = helpers.filter((h) => !h._dead);
  if (live.length === 0 || coordN >= n) {
    if (live.length === 0) {
      setSearchPar(0, large, false);
      mode = "inline";
    }
    return () => new Float32Array(0);
  }
  const { sab, ia, results, filled } = allocSab(n);
  Atomics.store(ia, OFF.next, coordN);
  Atomics.store(ia, OFF.jobStart, coordN);
  Atomics.store(ia, OFF.jobEnd, n);
  Atomics.store(ia, OFF.remaining, live.length);
  Atomics.store(ia, OFF.done, 0);
  Atomics.store(ia, OFF.error, 0);
  Atomics.store(ia, OFF.die, 0);
  Atomics.store(ia, OFF.chunk, 8);
  Atomics.store(ia, OFF.nJobs, n);
  const jobU8 = jobs instanceof Uint8Array ? jobs : new Uint8Array(jobs);
  for (const w of live) {
    try {
      const buf = jobU8.slice().buffer;
      w.postMessage({ type: "jobs", sab, jobs: buf }, [buf]);
    } catch (e) {
      console.info("kestrel search: jobs postMessage failed", String(e));
      setSearchPar(0, large, false);
      mode = "inline";
      return () => null;
    }
  }
  return () => {
    const ok = waitDone(ia);
    if (!ok) {
      mode = "inline";
      setSearchPar(0, large, false);
      return null;
    }
    for (let i = coordN; i < n; i++) {
      if (!filled[i]) {
        mode = "inline";
        setSearchPar(0, large, false);
        return null;
      }
    }
    const rest = new Float32Array(n - coordN);
    for (let i = coordN; i < n; i++) {
      rest[i - coordN] = results[i] ?? 0;
    }
    return rest;
  };
}

async function ensureHelpers(want: number, block: boolean): Promise<number> {
  if (
    block ||
    want <= 0 ||
    !workerScope.crossOriginIsolated ||
    typeof SharedArrayBuffer === "undefined"
  ) {
    terminateHelpers();
    mode = "inline";
    setSearchPar(0, large, false);
    return 0;
  }
  if (helpers.length === want && helpers.every((h) => !h._dead)) {
    setSearchPar(want, large, true);
    installHooks();
    mode = "par";
    return want;
  }
  terminateHelpers();
  hooksOn = false;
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
      mode = "inline";
      setSearchPar(0, large, false);
      return 0;
    }
    started.push(w);
  }
  helpers = started;
  mode = "par";
  setSearchPar(want, large, true);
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
      if (req.kind === "status") {
        workerScope.postMessage({
          id: req.id,
          ok: true,
          kind: "status",
          isolated: !!workerScope.crossOriginIsolated,
          helpers: helpers.length,
          mode,
          opts: strongestOpts(),
        });
        return;
      }
      large = !!req.large;
      const flagsOff = !!req.forceOff;
      const block = !!req.blockHelpers;
      const want = flagsOff || block ? 0 : helperCount(navigator.hardwareConcurrency, req.helpers);
      const h = await ensureHelpers(want, block || flagsOff);
      logMode(h, strongestOpts());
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
          const plan = game.botPlan(req.policy, req.player, req.seed);
          workerScope.postMessage({ id: req.id, ok: true, kind: "plan", plan });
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
