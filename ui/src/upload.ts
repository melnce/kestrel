import type { RecordJson } from "./types.ts";

export const ID_RE = /^[A-Za-z0-9_-]{8,64}$/;

const QUEUE_KEY = "kestrel.uploadQueue";
const BACKFILL_KEY = "kestrel.gamesBackfill";
const URL_KEY = "kestrel.uploadUrl";
const RECENT_KEY = "kestrel.recentGames";
const MAX_QUEUE = 20;

export type Outcome = null | "draw" | { win: number };

export type SandboxMeta = {
  v: 1;
  id: string;
  startedAt: string | null;
  savedAt: string;
  mode: "vs-bot";
  status: "finished" | "abandoned";
  outcome: Outcome;
  rounds: number;
  seed: number;
  humanSide: "a" | "b" | null;
  botSide: "a" | "b" | null;
  botPolicy: string | null;
  deckInfo: "open" | "closed" | null;
  undoCount: number | null;
  startedFrom: "new" | "position" | "replay" | null;
  showBotHandUsed: boolean | null;
  engineVersion: string;
};

export type SearchPlan = {
  round: number;
  ms: number;
  mode: "par" | "inline";
  helpers: number;
  top2: boolean;
  failCount: number;
};

export type SearchReport = {
  cores: number;
  isolated: boolean;
  plans: SearchPlan[];
};

export type GameEnvelope = SandboxMeta & { record: RecordJson; search?: SearchReport };

/** Status line after a successful vs-bot upload. */
export function formatUploadOk(search?: SearchReport | null): string {
  const plans = search?.plans;
  if (!plans?.length) return "Game uploaded";
  const n = plans.length;
  const full = plans.filter((p) => p.top2).length;
  const avgS = plans.reduce((a, p) => a + p.ms, 0) / n / 1000;
  const helpers = Math.max(...plans.map((p) => p.helpers));
  const moves = full === n ? `all ${n} moves` : `${full} of ${n} moves`;
  return `Game uploaded. Bot: full search on ${moves}, ${avgS.toFixed(1)} s on average, ${helpers} helpers`;
}

export type UploadStatus = "uploading" | "ok" | "fail";

export type ReplayResult = { over: boolean; outcome: Outcome };

type RecentGame = { id: string; at: number; title: string; record: RecordJson };

function recordsEqual(a: RecordJson, b: RecordJson): boolean {
  return JSON.stringify(a) === JSON.stringify(b);
}

export function newGameId(): string {
  if (typeof crypto !== "undefined" && typeof crypto.randomUUID === "function") {
    return crypto.randomUUID();
  }
  return `${Date.now()}-${Math.random().toString(36).slice(2, 10)}`;
}

export function uploadUrl(): string | null {
  try {
    const override = localStorage.getItem(URL_KEY);
    if (override) return override;
  } catch {
    /* ignore */
  }
  const host = location.hostname;
  if (host === "localhost" || host === "127.0.0.1" || host === "[::1]") return null;
  return "/api/games";
}

function loadQueue(): GameEnvelope[] {
  try {
    const raw = localStorage.getItem(QUEUE_KEY);
    if (!raw) return [];
    const parsed = JSON.parse(raw) as GameEnvelope[];
    return Array.isArray(parsed) ? parsed : [];
  } catch {
    return [];
  }
}

function saveQueue(items: GameEnvelope[]): void {
  try {
    localStorage.setItem(QUEUE_KEY, JSON.stringify(items.slice(0, MAX_QUEUE)));
  } catch {
    /* quota */
  }
}

export function enqueue(env: GameEnvelope): void {
  const next = loadQueue().filter((x) => x.id !== env.id);
  next.unshift(env);
  saveQueue(next);
}

export function dequeue(id: string): void {
  saveQueue(loadQueue().filter((x) => x.id !== id));
}

export type PostResult = "ok" | "reject" | "fail";

export async function postEnvelope(env: GameEnvelope, opts?: { keepalive?: boolean }): Promise<PostResult> {
  const url = uploadUrl();
  if (!url) return "fail";
  try {
    const res = await fetch(url, {
      method: "POST",
      headers: { "content-type": "application/json" },
      body: JSON.stringify(env),
      keepalive: Boolean(opts?.keepalive),
    });
    if (res.ok) return "ok";
    if (res.status === 400 || res.status === 413) return "reject";
    return "fail";
  } catch {
    return "fail";
  }
}

let flushing = false;

export async function retryQueuedUploads(): Promise<void> {
  if (flushing) return;
  const url = uploadUrl();
  if (!url) return;
  flushing = true;
  try {
    const items = loadQueue();
    for (const env of items) {
      const result = await postEnvelope(env);
      if (result === "ok" || result === "reject") dequeue(env.id);
    }
  } finally {
    flushing = false;
  }
}

export function uploadEnvelope(
  env: GameEnvelope,
  opts?: { keepalive?: boolean; onStatus?: (s: UploadStatus) => void },
): void {
  const url = uploadUrl();
  if (!url) return;
  opts?.onStatus?.("uploading");
  if (opts?.keepalive) {
    enqueue(env);
    void postEnvelope(env, { keepalive: true }).then((result) => {
      if (result === "ok") {
        dequeue(env.id);
        opts.onStatus?.("ok");
        void retryQueuedUploads();
      } else if (result === "reject") {
        dequeue(env.id);
        opts.onStatus?.("fail");
      } else {
        opts.onStatus?.("fail");
      }
    });
    return;
  }
  void postEnvelope(env).then((result) => {
    if (result === "ok") {
      dequeue(env.id);
      opts?.onStatus?.("ok");
      void retryQueuedUploads();
    } else if (result === "reject") {
      dequeue(env.id);
      opts?.onStatus?.("fail");
    } else {
      enqueue(env);
      opts?.onStatus?.("fail");
    }
  });
}

function loadRecent(): RecentGame[] {
  try {
    const raw = localStorage.getItem(RECENT_KEY);
    if (!raw) return [];
    const parsed = JSON.parse(raw) as RecentGame[];
    return Array.isArray(parsed) ? parsed : [];
  } catch {
    return [];
  }
}

function backfillDone(): boolean {
  try {
    return localStorage.getItem(BACKFILL_KEY) === "1";
  } catch {
    return false;
  }
}

function markBackfillDone(): void {
  try {
    localStorage.setItem(BACKFILL_KEY, "1");
  } catch {
    /* quota */
  }
}

export async function backfillRecentGames(
  replay: (record: RecordJson) => ReplayResult,
  engineVersion: string,
): Promise<void> {
  if (backfillDone()) return;
  const url = uploadUrl();
  if (!url) return;
  const seen: RecordJson[] = [];
  const pending: GameEnvelope[] = [];
  for (const entry of loadRecent()) {
    if (!entry?.title?.startsWith("vs-bot")) continue;
    if (typeof entry.id !== "string" || !ID_RE.test(entry.id)) continue;
    if (!entry.record || typeof entry.record !== "object") continue;
    if (seen.some((r) => recordsEqual(r, entry.record))) continue;
    seen.push(entry.record);
    let status: "finished" | "abandoned" = "abandoned";
    let outcome: Outcome = null;
    try {
      const result = replay(entry.record);
      if (result.over) {
        status = "finished";
        outcome = result.outcome;
      }
    } catch {
      /* unreadable record → abandoned */
    }
    const seed = typeof entry.record.meta?.seed === "number" ? entry.record.meta.seed : 0;
    pending.push({
      v: 1,
      id: entry.id,
      startedAt: null,
      savedAt: new Date(entry.at).toISOString(),
      mode: "vs-bot",
      status,
      outcome,
      rounds: Array.isArray(entry.record.rounds) ? entry.record.rounds.length : 0,
      seed,
      humanSide: null,
      botSide: null,
      botPolicy: null,
      deckInfo: null,
      undoCount: null,
      startedFrom: null,
      showBotHandUsed: null,
      engineVersion,
      record: entry.record,
    });
  }
  for (const env of pending) {
    const result = await postEnvelope(env);
    if (result === "ok" || result === "reject") continue;
    enqueue(env);
    return;
  }
  markBackfillDone();
}
