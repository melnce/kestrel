import { createHash } from "node:crypto";
import { get, list, put } from "@vercel/blob";

// Match logs of the real game client, sent by ui/public/tracker/tracker.ps1.
// Player names and account ids are removed here, before anything is stored.

const ID_RE = /^[a-f0-9]{24}$/;
const MAX_BODY = 4 * 1024 * 1024;
const HEADERS = { "Cache-Control": "no-store", "Content-Type": "application/json" } as const;
const GET_OPTS = { access: "private" as const, useCache: false };

export type BlobStore = { put: typeof put; list: typeof list; get: typeof get };
type Obj = Record<string, unknown>;

export type Summary = {
  queue: string | null;
  mySeat: number;
  myDeck: string | null;
  /** Avatars by seat. Cosmetic: they need not match the deck's Legendary. */
  avatars: (string | null)[];
  myLegendary: string | null;
  /** Known only from a revealed Legendary or a Game Start summon, otherwise null. */
  oppLegendary: string | null;
  /** The opponent holds one card more than usual in round 1 (a Game Start that adds a card). */
  oppStartedWithExtraCard: boolean | null;
  myCards: string[];
  oppRevealed: string[];
  outcome: string | null;
  reason: string | null;
  rounds: number;
  endedAt: string | null;
  complete: boolean;
  eventTypes: Record<string, number>;
};

function json(status: number, body: unknown): Response {
  return new Response(JSON.stringify(body), { status, headers: HEADERS });
}

function storageFail(): Response {
  console.error("blob store error");
  return json(502, { error: "storage failed" });
}

function prefix(env: NodeJS.ProcessEnv = process.env): string {
  return `matches/${env.VERCEL_ENV || "development"}/`;
}

function isObj(v: unknown): v is Obj {
  return typeof v === "object" && v !== null && !Array.isArray(v);
}

function str(v: unknown): string | null {
  return typeof v === "string" && v !== "" ? v : null;
}

/** One JSON object per line. A cut-off last line (game crashed) is dropped. */
export function parseLog(text: string): Obj[] | null {
  const lines = text.replace(/^\uFEFF/, "").split(/\r?\n/).filter((l) => l.trim() !== "");
  const events: Obj[] = [];
  for (let i = 0; i < lines.length; i++) {
    try {
      const e: unknown = JSON.parse(lines[i]);
      if (!isObj(e) || typeof e.t !== "string") return null;
      events.push(e);
    } catch {
      if (i !== lines.length - 1) return null;
    }
  }
  const match = events.find((e) => e.t === "match");
  if (!match || (match.localSeat !== 0 && match.localSeat !== 1)) return null;
  return events;
}

// Tokens that a Legendary's Game Start summons.
const GAME_START: Record<string, string> = { Zombie: "C00042_SC", "Little Pig": "C00046_MC" };

// Fields of a player entry that identify a person. Nested objects (deck, commander) stay.
const PERSONAL = /name|tag|account|user|steam|avatar|email|^id$|id$/i;
// Ids of game content (cards C00065_MC, Legendaries H0008) are never personal.
const CONTENT = /^[A-Z]\d{3,}(_|$)/;

/** Replaces both players' names and ids by "player0"/"player1" and hashes the log id. */
export function scrub(events: Obj[]): Obj[] {
  const secrets = new Map<string, string>();
  for (const e of events) {
    if (e.t !== "match" || !Array.isArray(e.players)) continue;
    e.players.forEach((p, i) => {
      if (!isObj(p)) return;
      const label = `player${typeof p.seat === "number" ? p.seat : i}`;
      for (const [k, v] of Object.entries(p)) {
        if (!PERSONAL.test(k) || CONTENT.test(String(v))) continue;
        if ((typeof v === "string" && v !== "") || typeof v === "number") secrets.set(String(v), label);
      }
    });
  }
  const long = [...secrets.keys()].filter((s) => s.length >= 4).sort((a, b) => b.length - a.length);
  const clean = (v: unknown, k: string, parent: Obj | null, inPlayer: boolean): unknown => {
    if (Array.isArray(v)) return v.map((x) => clean(x, k, null, inPlayer));
    if (isObj(v)) {
      const out: Obj = {};
      const player = k === "players";
      for (const [ck, cv] of Object.entries(v)) out[ck] = clean(cv, ck, v, player);
      return out;
    }
    if (inPlayer && PERSONAL.test(k) && (typeof v === "string" || typeof v === "number")) {
      return secrets.get(String(v)) ?? v;
    }
    if (k === "logId" && v != null) return hash(String(v));
    if (typeof v !== "string") return v;
    // A card or location may share its name with a player.
    if (k === "name" && parent && ("base" in parent || "key" in parent || "index" in parent)) return v;
    const exact = secrets.get(v);
    if (exact) return exact;
    let s = v;
    for (const name of long) if (s.includes(name)) s = s.split(name).join(secrets.get(name) as string);
    return s;
  };
  return events.map((e) => clean(e, "", null, false) as Obj);
}

function hash(s: string): string {
  return createHash("sha256").update(s).digest("hex").slice(0, 24);
}

/** Card id without the art variant, e.g. C00065_MC_V00000 -> C00065_MC. */
function cardKey(card: unknown): string | null {
  if (!isObj(card)) return null;
  const k = str(card.base) ?? str(card.key);
  return k ? k.split("_V")[0] : null;
}

/** In-client ids of Legendaries end in MC (character) or SC (spell). */
function isLegendary(key: string): boolean {
  return /_[MS]C$/.test(key);
}

export function summarize(events: Obj[]): Summary {
  const match = events.find((e) => e.t === "match") as Obj;
  const mySeat = match.localSeat as number;
  const s: Summary = {
    queue: str(match.queue),
    mySeat,
    myDeck: null,
    avatars: [null, null],
    myLegendary: null,
    oppLegendary: null,
    oppStartedWithExtraCard: null,
    myCards: [],
    oppRevealed: [],
    outcome: null,
    reason: null,
    rounds: 0,
    endedAt: null,
    complete: false,
    eventTypes: {},
  };
  for (const p of Array.isArray(match.players) ? match.players : []) {
    if (!isObj(p) || (p.seat !== 0 && p.seat !== 1)) continue;
    if (isObj(p.commander)) s.avatars[p.seat] = str(p.commander.name) ?? cardKey(p.commander);
    if (p.seat === mySeat && isObj(p.deck)) {
      s.myDeck = str(p.deck.name);
      const cards = Array.isArray(p.deck.cards) ? p.deck.cards : [];
      // The list also holds a "Tower" entry, which is no card.
      s.myCards = cards.map(cardKey).filter((k): k is string => k !== null && CONTENT.test(k));
      s.myLegendary = s.myCards.find(isLegendary) ?? null;
    }
  }
  const seen = new Set<string>();
  const opp = 1 - mySeat;
  let started = false; // the first location ends the Game Start step
  for (const e of events) {
    const t = e.t as string;
    s.eventTypes[t] = (s.eventTypes[t] ?? 0) + 1;
    if (typeof e.round === "number") s.rounds = Math.max(s.rounds, e.round);
    if (t === "reveal" && e.seat === opp) {
      const k = cardKey(e.card);
      if (k) {
        seen.add(k);
        if (isLegendary(k)) s.oppLegendary = k;
      }
    }
    if (t === "location") started = true;
    if (t === "summon" && !started && e.seat === opp && isObj(e.card)) {
      s.oppLegendary ??= GAME_START[str(e.card.name) ?? ""] ?? null;
    }
    if (t === "phase" && e.phase === "placement" && e.round === 1 && Array.isArray(e.hand)) {
      s.oppStartedWithExtraCard = typeof e.hand[opp] === "number" ? e.hand[opp] > 5 : null;
    }
    if (t === "end") {
      s.complete = true;
      s.outcome = str(e.outcome);
      s.reason = str(e.reason);
      s.endedAt = str(e.utc);
    }
  }
  s.oppRevealed = [...seen];
  return s;
}

export function createHandlers(store: BlobStore): {
  GET: (req: Request) => Promise<Response>;
  POST: (req: Request) => Promise<Response>;
} {
  async function read(pathname: string): Promise<unknown | null> {
    const r = await store.get(pathname, GET_OPTS);
    if (!r || r.statusCode !== 200 || !r.stream) return null;
    return JSON.parse(await new Response(r.stream).text()) as unknown;
  }

  async function POST(req: Request): Promise<Response> {
    const declared = req.headers.get("content-length");
    if (declared && Number(declared) > MAX_BODY) return json(413, { error: "body too large" });
    const buf = new Uint8Array(await req.arrayBuffer());
    if (buf.byteLength > MAX_BODY) return json(413, { error: "body too large" });
    const raw = parseLog(new TextDecoder().decode(buf));
    if (!raw) return json(400, { error: "not a match log" });
    const match = raw.find((e) => e.t === "match") as Obj;
    const id = hash(str(match.logId) ?? JSON.stringify(match));
    const events = scrub(raw);
    const stored = { v: 1, id, receivedAt: new Date().toISOString(), events };
    try {
      await store.put(`${prefix()}${id}.json`, JSON.stringify(stored), {
        access: "private",
        allowOverwrite: true,
        addRandomSuffix: false,
        contentType: "application/json",
      });
    } catch {
      return storageFail();
    }
    return json(200, { ok: true, id });
  }

  async function GET(req: Request): Promise<Response> {
    const url = new URL(req.url);
    try {
      const id = url.searchParams.get("id");
      if (id != null) {
        if (!ID_RE.test(id)) return json(400, { error: "invalid id" });
        const found = await read(`${prefix()}${id}.json`);
        if (!isObj(found)) return json(404, { error: "not found" });
        return json(200, { ...found, summary: summarize(found.events as Obj[]) });
      }
      const n = Number(url.searchParams.get("limit") ?? "20");
      if (!Number.isInteger(n) || n < 1) return json(400, { error: "invalid limit" });
      const blobs: { pathname: string; uploadedAt: Date }[] = [];
      let cursor: string | undefined;
      do {
        const page = await store.list({ prefix: prefix(), cursor });
        blobs.push(...page.blobs);
        cursor = page.hasMore ? page.cursor : undefined;
      } while (cursor);
      blobs.sort((a, b) => b.uploadedAt.getTime() - a.uploadedAt.getTime());
      const top = await Promise.all(blobs.slice(0, Math.min(100, n)).map((b) => read(b.pathname)));
      // Summaries are made on read, so games saved by an older version get new fields too.
      const matches = top.filter(isObj).map(({ events, ...rest }) => ({ ...rest, summary: summarize(events as Obj[]) }));
      return json(200, { total: blobs.length, matches });
    } catch {
      return storageFail();
    }
  }

  return { GET, POST };
}

const handlers = createHandlers({ put, list, get });
export const GET = handlers.GET;
export const POST = handlers.POST;
