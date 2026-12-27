import { get, list, put } from "@vercel/blob";

export const ID_RE = /^[A-Za-z0-9_-]{8,64}$/;
const MAX_BODY = 1024 * 1024;
const HEADERS = { "Cache-Control": "no-store", "Content-Type": "application/json" } as const;
const GET_OPTS = { access: "private" as const, useCache: false };

export type BlobStore = {
  put: typeof put;
  list: typeof list;
  get: typeof get;
};

type Envelope = {
  v: 1;
  id: string;
  startedAt: string | null;
  savedAt: string;
  mode: "vs-bot";
  status: "finished" | "abandoned";
  outcome: null | "draw" | { win: 0 | 1 };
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
  record: Record<string, unknown>;
  search?: {
    cores: number;
    isolated: boolean;
    plans: {
      round: number;
      ms: number;
      mode: "par" | "inline";
      helpers: number;
      top2: boolean;
      failCount: number;
    }[];
  };
  receivedAt?: string;
};

function json(status: number, body: unknown): Response {
  return new Response(JSON.stringify(body), { status, headers: HEADERS });
}

function storageFail(): Response {
  console.error("blob store error");
  return json(502, { error: "storage failed" });
}

export function envName(env: NodeJS.ProcessEnv = process.env): string {
  return env.VERCEL_ENV || "development";
}

export function blobPath(id: string, env: NodeJS.ProcessEnv = process.env): string {
  return `games/${envName(env)}/${id}.json`;
}

function isObj(v: unknown): v is Record<string, unknown> {
  return typeof v === "object" && v !== null && !Array.isArray(v);
}

function isSide(v: unknown): v is "a" | "b" {
  return v === "a" || v === "b";
}

function isOutcome(v: unknown): v is Envelope["outcome"] {
  if (v === null || v === "draw") return true;
  return isObj(v) && (v.win === 0 || v.win === 1);
}

function isSearchPlan(v: unknown): v is NonNullable<Envelope["search"]>["plans"][number] {
  if (!isObj(v)) return false;
  if (typeof v.round !== "number" || !Number.isFinite(v.round)) return false;
  if (typeof v.ms !== "number" || !Number.isFinite(v.ms) || v.ms < 0) return false;
  if (v.mode !== "par" && v.mode !== "inline") return false;
  if (typeof v.helpers !== "number" || !Number.isFinite(v.helpers) || v.helpers < 0) return false;
  if (typeof v.top2 !== "boolean") return false;
  if (typeof v.failCount !== "number" || !Number.isFinite(v.failCount) || v.failCount < 0) return false;
  return true;
}

function isSearch(v: unknown): v is NonNullable<Envelope["search"]> {
  if (!isObj(v)) return false;
  if (typeof v.cores !== "number" || !Number.isFinite(v.cores) || v.cores < 0) return false;
  if (typeof v.isolated !== "boolean") return false;
  if (!Array.isArray(v.plans) || !v.plans.every(isSearchPlan)) return false;
  return true;
}

function validateEnvelope(v: unknown): Envelope | null {
  if (!isObj(v)) return null;
  if (v.v !== 1) return null;
  if (typeof v.id !== "string" || !ID_RE.test(v.id)) return null;
  if (!(typeof v.startedAt === "string" || v.startedAt === null)) return null;
  if (typeof v.savedAt !== "string") return null;
  if (v.mode !== "vs-bot") return null;
  if (v.status !== "finished" && v.status !== "abandoned") return null;
  if (!isOutcome(v.outcome)) return null;
  if (typeof v.rounds !== "number" || !Number.isFinite(v.rounds) || v.rounds < 0) return null;
  if (typeof v.seed !== "number" || !Number.isFinite(v.seed)) return null;
  if (!(v.humanSide === null || isSide(v.humanSide))) return null;
  if (!(v.botSide === null || isSide(v.botSide))) return null;
  if (!(v.botPolicy === null || typeof v.botPolicy === "string")) return null;
  if (!(v.deckInfo === null || v.deckInfo === "open" || v.deckInfo === "closed")) return null;
  if (!(v.undoCount === null || (typeof v.undoCount === "number" && Number.isFinite(v.undoCount) && v.undoCount >= 0))) {
    return null;
  }
  if (
    !(
      v.startedFrom === null ||
      v.startedFrom === "new" ||
      v.startedFrom === "position" ||
      v.startedFrom === "replay"
    )
  ) {
    return null;
  }
  if (!(v.showBotHandUsed === null || typeof v.showBotHandUsed === "boolean")) return null;
  if (typeof v.engineVersion !== "string") return null;
  if (!isObj(v.record)) return null;
  if (v.search !== undefined && !isSearch(v.search)) return null;
  const env: Envelope = {
    v: 1,
    id: v.id,
    startedAt: v.startedAt,
    savedAt: v.savedAt,
    mode: "vs-bot",
    status: v.status,
    outcome: v.outcome,
    rounds: v.rounds,
    seed: v.seed,
    humanSide: v.humanSide,
    botSide: v.botSide,
    botPolicy: v.botPolicy,
    deckInfo: v.deckInfo,
    undoCount: v.undoCount,
    startedFrom: v.startedFrom,
    showBotHandUsed: v.showBotHandUsed,
    engineVersion: v.engineVersion,
    record: v.record,
  };
  if (v.search !== undefined) env.search = v.search as Envelope["search"];
  return env;
}

async function readStream(stream: ReadableStream<Uint8Array>): Promise<string> {
  return new Response(stream).text();
}

async function readBlob(store: BlobStore, pathname: string): Promise<unknown | null> {
  const result = await store.get(pathname, GET_OPTS);
  if (!result || result.statusCode !== 200 || !result.stream) return null;
  const text = await readStream(result.stream);
  return JSON.parse(text) as unknown;
}

export function createHandlers(store: BlobStore): { GET: (req: Request) => Promise<Response>; POST: (req: Request) => Promise<Response> } {
  async function POST(req: Request): Promise<Response> {
    try {
      const declared = req.headers.get("content-length");
      if (declared && Number(declared) > MAX_BODY) return json(413, { error: "body too large" });
      const buf = new Uint8Array(await req.arrayBuffer());
      if (buf.byteLength > MAX_BODY) return json(413, { error: "body too large" });
      let parsed: unknown;
      try {
        parsed = JSON.parse(new TextDecoder().decode(buf));
      } catch {
        return json(400, { error: "invalid json" });
      }
      const env = validateEnvelope(parsed);
      if (!env) return json(400, { error: "invalid envelope" });
      const stored = { ...env, receivedAt: new Date().toISOString() };
      await store.put(blobPath(env.id), JSON.stringify(stored), {
        access: "private",
        allowOverwrite: true,
        addRandomSuffix: false,
        contentType: "application/json",
      });
      return json(200, { ok: true, id: env.id });
    } catch {
      return storageFail();
    }
  }

  async function GET(req: Request): Promise<Response> {
    try {
      const url = new URL(req.url);
      const id = url.searchParams.get("id");
      if (id != null) {
        if (!ID_RE.test(id)) return json(400, { error: "invalid id" });
        let parsed: unknown;
        try {
          parsed = await readBlob(store, blobPath(id));
        } catch {
          return storageFail();
        }
        if (parsed == null) return json(404, { error: "not found" });
        return json(200, parsed);
      }

      let limit = 20;
      if (url.searchParams.has("limit")) {
        const n = Number(url.searchParams.get("limit"));
        if (!Number.isInteger(n) || n < 1) return json(400, { error: "invalid limit" });
        limit = Math.min(100, n);
      }

      const prefix = `games/${envName()}/`;
      const blobs: { pathname: string; uploadedAt: Date }[] = [];
      let cursor: string | undefined;
      for (;;) {
        const page = await store.list({ prefix, cursor });
        blobs.push(...page.blobs);
        if (!page.hasMore || !page.cursor) break;
        cursor = page.cursor;
      }
      blobs.sort((a, b) => b.uploadedAt.getTime() - a.uploadedAt.getTime());
      const top = blobs.slice(0, limit);
      const games: unknown[] = [];
      for (const b of top) {
        let parsed: unknown;
        try {
          parsed = await readBlob(store, b.pathname);
        } catch {
          return storageFail();
        }
        if (!isObj(parsed)) continue;
        const rest = { ...parsed };
        delete rest.record;
        games.push(rest);
      }
      return json(200, { games });
    } catch {
      return storageFail();
    }
  }

  return { GET, POST };
}

const handlers = createHandlers({ put, list, get });
export const GET = handlers.GET;
export const POST = handlers.POST;
