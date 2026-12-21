import BotWorker from "./bot-worker.ts?worker";
import type { Game } from "../pkg/kestrel_wasm.js";
import type { GameView, Plan } from "./types.ts";

/** Plug-in bot: later an out-of-process bot can implement this without touching the rest. */
export interface Bot {
  mulligan(view: GameView): Promise<number>;
  plan(view: GameView): Promise<Plan>;
}

type WorkerOk = { id: number; ok: true; kind: "plan"; plan: string } | { id: number; ok: true; kind: "mulligan"; mask: number };
type WorkerErr = { id: number; ok: false; error: string };
type WorkerMsg = WorkerOk | WorkerErr;

let shared: Worker | null = null;
let nextId = 1;
const pending = new Map<number, { resolve: (v: WorkerOk) => void; reject: (e: Error) => void }>();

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

function callWorker(body: {
  kind: "plan" | "mulligan";
  snapshot: string;
  policy: string;
  player: number;
  seed: number;
  deckInfo: "open" | "closed";
}): Promise<WorkerOk> {
  const id = nextId++;
  return new Promise((resolve, reject) => {
    pending.set(id, { resolve, reject });
    botWorker().postMessage({ id, ...body });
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
      return JSON.parse(msg.plan) as Plan;
    },
  };
}
