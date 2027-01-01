import BotWorker from "./bot-worker.ts?worker";
import { parseParFlags } from "./par.ts";
import type { Game } from "../pkg/kestrel_wasm.js";
import type { GameView, Plan } from "./types.ts";
import type { SearchPlan } from "./upload.ts";

/** Plug-in bot: later an out-of-process bot can implement this without touching the rest. */
export interface Bot {
  mulligan(view: GameView): Promise<number>;
  plan(view: GameView): Promise<Plan>;
}

type WorkerOk =
  | { id: number; ok: true; kind: "plan"; plan: string; decision?: string; search?: SearchPlan }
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
      maxJobs?: number;
      maxIntern?: number;
      maxJobsBytes?: number;
      maxWorldsBytes?: number;
      maxLeafJobs?: number;
      maxLeafBytes?: number;
      maxOmJobs?: number;
      maxOmBytes?: number;
      maxOmSlot?: number;
    }
  | { id: number; ok: true; kind: "killed" };
type WorkerErr = { id: number; ok: false; error: string };
type WorkerMsg = WorkerOk | WorkerErr;

let shared: Worker | null = null;
let nextId = 1;
const pending = new Map<number, { resolve: (v: WorkerOk) => void; reject: (e: Error) => void }>();
let lastSearchPlan: SearchPlan | null = null;

function botWorker(): Worker {
  if (!shared) {
    shared = new BotWorker();
    shared.onmessage = (ev: MessageEvent<WorkerMsg>) => {
      const msg = ev.data;
      const wait = pending.get(msg.id);
      if (!wait) return;
      pending.delete(msg.id);
      if (!msg.ok) wait.reject(new Error(msg.error));
      else wait.resolve(msg);
    };
    shared.onerror = (ev) => {
      const err = new Error(ev.message || "bot worker error");
      for (const wait of pending.values()) wait.reject(err);
      pending.clear();
    };
  }
  return shared;
}

function parFields(): {
  helpers?: number;
  large: boolean;
  top2: boolean;
  top2Off: boolean;
  oppm?: number;
  omown?: number;
  lean?: number;
  forceOff: boolean;
  blockHelpers: boolean;
  hangWorlds: boolean;
  failWorlds: boolean;
  hangOm: boolean;
  failOm: boolean;
  hangMs?: number;
} {
  const flags = parseParFlags(typeof location !== "undefined" ? location.search : "");
  const w = globalThis as {
    __kestrelBlockHelpers?: boolean;
    __kestrelHelpers?: number;
    __kestrelHangWorlds?: boolean;
    __kestrelFailWorlds?: boolean;
    __kestrelHangOm?: boolean;
    __kestrelFailOm?: boolean;
    __kestrelTop2?: boolean;
    __kestrelOppm?: number;
    __kestrelOmown?: number;
    __kestrelLean?: number;
    __kestrelHangMs?: number;
  };
  const top2 = flags.top2 || !!w.__kestrelTop2;
  const hangMs = w.__kestrelHangMs;
  const oppm =
    typeof w.__kestrelOppm === "number" && Number.isFinite(w.__kestrelOppm)
      ? w.__kestrelOppm
      : flags.oppm;
  const omown =
    typeof w.__kestrelOmown === "number" && Number.isFinite(w.__kestrelOmown)
      ? w.__kestrelOmown
      : flags.omown;
  const lean =
    typeof w.__kestrelLean === "number" && Number.isFinite(w.__kestrelLean)
      ? w.__kestrelLean
      : flags.lean;
  return {
    helpers: w.__kestrelHelpers ?? flags.helpers,
    large: flags.large,
    top2,
    top2Off: flags.top2Off && !top2,
    oppm,
    omown,
    lean,
    forceOff: flags.forceOff,
    blockHelpers: flags.blockHelpers || !!w.__kestrelBlockHelpers,
    hangWorlds: !!w.__kestrelHangWorlds,
    failWorlds: !!w.__kestrelFailWorlds,
    hangOm: !!w.__kestrelHangOm,
    failOm: !!w.__kestrelFailOm,
    hangMs: typeof hangMs === "number" && Number.isFinite(hangMs) ? hangMs : undefined,
  };
}

function callWorker(body: Record<string, unknown>): Promise<WorkerOk> {
  const id = nextId++;
  return new Promise((resolve, reject) => {
    pending.set(id, { resolve, reject });
    botWorker().postMessage({ id, ...parFields(), ...body });
  });
}

export function wasmBot(
  game: Game,
  policy: string,
  player: 0 | 1,
  seedBase: number,
  deckInfo: "open" | "closed",
): Bot {
  let n = 0;
  const nextSeed = (): number => {
    n += 1;
    return (seedBase + n * 1_000_003) >>> 0;
  };
  return {
    async mulligan(_view: GameView): Promise<number> {
      game.setDeckInfo(deckInfo);
      return game.botMulligan(policy, player, nextSeed());
    },
    async plan(_view: GameView): Promise<Plan> {
      game.setDeckInfo(deckInfo);
      return JSON.parse(game.botPlan(policy, player, nextSeed())) as Plan;
    },
  };
}

/** Bot that runs `Game.botPlan` / `botMulligan` on a Web Worker from a snapshot. */
export function workerBot(
  getSnapshot: () => string,
  policy: string,
  player: 0 | 1,
  seedBase: number,
  deckInfo: "open" | "closed",
): Bot {
  let n = 0;
  const nextSeed = (): number => {
    n += 1;
    return (seedBase + n * 1_000_003) >>> 0;
  };
  return {
    async mulligan(_view: GameView): Promise<number> {
      const msg = await callWorker({
        kind: "mulligan",
        snapshot: getSnapshot(),
        policy,
        player,
        seed: nextSeed(),
        deckInfo,
      });
      if (msg.kind !== "mulligan") throw new Error("expected mulligan");
      return msg.mask;
    },
    async plan(_view: GameView): Promise<Plan> {
      const msg = await callWorker({
        kind: "plan",
        snapshot: getSnapshot(),
        policy,
        player,
        seed: nextSeed(),
        deckInfo,
      });
      if (msg.kind !== "plan") throw new Error("expected plan");
      lastSearchPlan = msg.search ?? null;
      return JSON.parse(msg.plan) as Plan;
    },
  };
}

/** Direct worker `botPlan` for tests (same path as vs-bot). */
export async function workerPlan(
  snapshot: string,
  policy: string,
  player: number,
  seed: number,
  deckInfo: "open" | "closed" = "closed",
): Promise<string> {
  const msg = await callWorker({ kind: "plan", snapshot, policy, player, seed, deckInfo });
  if (msg.kind !== "plan") throw new Error("expected plan");
  lastSearchPlan = msg.search ?? null;
  return msg.plan;
}

export type SearchDecision = {
  plan: unknown;
  mix: unknown;
  pBits: number[];
  vBits: number;
};

/** Last strongest/matrix decision from the worker (plan, mix, probability and value bits). */
export async function workerPlanDecision(
  snapshot: string,
  policy: string,
  player: number,
  seed: number,
  deckInfo: "open" | "closed" = "closed",
): Promise<SearchDecision> {
  const msg = await callWorker({ kind: "plan", snapshot, policy, player, seed, deckInfo });
  if (msg.kind !== "plan") throw new Error("expected plan");
  lastSearchPlan = msg.search ?? null;
  const d = JSON.parse(msg.decision ?? "null") as SearchDecision | null;
  if (!d || d.pBits == null || d.vBits == null) {
    throw new Error("lastSearchDecision missing");
  }
  return d;
}

export function takeLastSearchPlan(): SearchPlan | null {
  const x = lastSearchPlan;
  lastSearchPlan = null;
  return x;
}

export async function workerParStatus(): Promise<{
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
  maxJobs?: number;
  maxIntern?: number;
  maxJobsBytes?: number;
  maxWorldsBytes?: number;
  maxLeafJobs?: number;
  maxLeafBytes?: number;
  maxOmJobs?: number;
  maxOmBytes?: number;
  maxOmSlot?: number;
}> {
  const msg = await callWorker({ kind: "status" });
  if (msg.kind !== "status") throw new Error("expected status");
  return msg;
}

export async function workerKillHelper(): Promise<void> {
  await callWorker({ kind: "kill-helper" });
}

export function shutdownBotWorkers(): void {
  if (!shared) return;
  try {
    shared.postMessage({ id: nextId++, kind: "shutdown" });
  } catch {
    /* ignore */
  }
  shared.terminate();
  shared = null;
  const err = new Error("bot worker shutdown");
  for (const wait of pending.values()) wait.reject(err);
  pending.clear();
}
