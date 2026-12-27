import assert from "node:assert/strict";
import { afterEach, beforeEach, mock, test } from "node:test";
import type { ListBlobResultBlob } from "@vercel/blob";
import { createHandlers, type BlobStore } from "../api/games.ts";

type Stored = { body: string; uploadedAt: Date };

const MAX_BODY = 1024 * 1024;

function validEnvelope(over: Record<string, unknown> = {}): Record<string, unknown> {
  return {
    v: 1,
    id: "gameid01",
    startedAt: "2026-01-01T00:00:00.000Z",
    savedAt: "2026-01-01T00:01:00.000Z",
    mode: "vs-bot",
    status: "finished",
    outcome: { win: 0 },
    rounds: 5,
    seed: 1,
    humanSide: "a",
    botSide: "b",
    botPolicy: "strongest",
    deckInfo: "closed",
    undoCount: 0,
    startedFrom: "new",
    showBotHandUsed: false,
    engineVersion: "test",
    record: { version: 1, start: "{}", mulligans: [0, 0], rounds: [], meta: {} },
    ...over,
  };
}

function textStream(s: string): ReadableStream<Uint8Array> {
  const bytes = new TextEncoder().encode(s);
  return new ReadableStream({
    start(controller) {
      controller.enqueue(bytes);
      controller.close();
    },
  });
}

type PutCall = { pathname: string; body: string; opts: Record<string, unknown> };
type GetCall = { pathname: string; opts: Record<string, unknown> };
type ListCall = { opts: Record<string, unknown> };

function mockStore(init?: {
  pages?: ListBlobResultBlob[][];
  files?: Map<string, Stored>;
  fail?: "put" | "list" | "get";
}): {
  store: BlobStore;
  files: Map<string, Stored>;
  puts: PutCall[];
  gets: GetCall[];
  lists: ListCall[];
} {
  const files = init?.files ?? new Map<string, Stored>();
  const puts: PutCall[] = [];
  const gets: GetCall[] = [];
  const lists: ListCall[] = [];
  const pages = init?.pages;
  let pageIndex = 0;

  const store = {
    put: async (pathname: string, body: string | ArrayBuffer | Blob, opts: Record<string, unknown>) => {
      if (init?.fail === "put") throw new Error("put failed token=SECRET");
      const text = typeof body === "string" ? body : String(body);
      puts.push({ pathname, body: text, opts });
      files.set(pathname, { body: text, uploadedAt: new Date() });
      return {
        url: `https://blob.test/${pathname}`,
        downloadUrl: `https://blob.test/${pathname}?download=1`,
        pathname,
        contentType: "application/json",
        contentDisposition: "inline",
        etag: "etag",
      };
    },
    list: async (opts?: { prefix?: string; cursor?: string }) => {
      if (init?.fail === "list") throw new Error("list failed token=SECRET");
      lists.push({ opts: (opts ?? {}) as Record<string, unknown> });
      if (pages) {
        if (!opts?.cursor) pageIndex = 0;
        const blobs = pages[pageIndex] ?? [];
        const hasMore = pageIndex + 1 < pages.length;
        const cursor = hasMore ? `p${pageIndex + 1}` : undefined;
        pageIndex += 1;
        return { blobs, hasMore, cursor };
      }
      const prefix = typeof opts?.prefix === "string" ? opts.prefix : "";
      const blobs: ListBlobResultBlob[] = [...files.entries()]
        .filter(([path]) => path.startsWith(prefix))
        .map(([pathname, f]) => ({
          url: `https://blob.test/${pathname}`,
          downloadUrl: `https://blob.test/${pathname}?download=1`,
          pathname,
          size: f.body.length,
          uploadedAt: f.uploadedAt,
          etag: "etag",
        }));
      return { blobs, hasMore: false };
    },
    get: async (urlOrPathname: string, opts: Record<string, unknown>) => {
      if (init?.fail === "get") throw new Error("get failed token=SECRET");
      gets.push({ pathname: urlOrPathname, opts });
      const f = files.get(urlOrPathname);
      if (!f) return null;
      return {
        statusCode: 200,
        stream: textStream(f.body),
        headers: new Headers(),
        blob: {
          url: `https://blob.test/${urlOrPathname}`,
          downloadUrl: `https://blob.test/${urlOrPathname}?download=1`,
          pathname: urlOrPathname,
          contentType: "application/json",
          contentDisposition: "inline",
          cacheControl: "no-store",
          etag: "etag",
          size: f.body.length,
          uploadedAt: f.uploadedAt,
        },
      };
    },
  } as unknown as BlobStore;
  return { store, files, puts, gets, lists };
}

function noStore(res: Response): void {
  assert.equal(res.headers.get("Cache-Control"), "no-store");
}

let envBackup: string | undefined;

beforeEach(() => {
  envBackup = process.env.VERCEL_ENV;
  process.env.VERCEL_ENV = "preview";
});

afterEach(() => {
  if (envBackup === undefined) delete process.env.VERCEL_ENV;
  else process.env.VERCEL_ENV = envBackup;
});

test("POST stores at games/<env>/<id>.json with private overwrite options", async () => {
  const { store, puts } = mockStore();
  const { POST } = createHandlers(store);
  const env = validEnvelope();
  const res = await POST(
    new Request("https://example.test/api/games", {
      method: "POST",
      headers: { "content-type": "application/json" },
      body: JSON.stringify(env),
    }),
  );
  noStore(res);
  assert.equal(res.status, 200);
  assert.deepEqual(await res.json(), { ok: true, id: "gameid01" });
  assert.equal(puts.length, 1);
  assert.equal(puts[0]!.pathname, "games/preview/gameid01.json");
  assert.equal(puts[0]!.opts.access, "private");
  assert.equal(puts[0]!.opts.allowOverwrite, true);
  assert.equal(puts[0]!.opts.addRandomSuffix, false);
  const stored = JSON.parse(puts[0]!.body) as Record<string, unknown>;
  assert.equal(stored.id, "gameid01");
  assert.equal(stored.v, 1);
  assert.equal(typeof stored.receivedAt, "string");
  assert.ok(!Number.isNaN(Date.parse(stored.receivedAt as string)));
  assert.deepEqual(stored.record, env.record);
});

test("POST without VERCEL_ENV uses development path", async () => {
  delete process.env.VERCEL_ENV;
  const { store, puts } = mockStore();
  const { POST } = createHandlers(store);
  const res = await POST(
    new Request("https://example.test/api/games", {
      method: "POST",
      headers: { "content-type": "application/json" },
      body: JSON.stringify(validEnvelope({ id: "devenv01" })),
    }),
  );
  assert.equal(res.status, 200);
  assert.equal(puts[0]!.pathname, "games/development/devenv01.json");
});

test("POST of the same id overwrites", async () => {
  const { store, puts } = mockStore();
  const { POST } = createHandlers(store);
  const first = await POST(
    new Request("https://example.test/api/games", {
      method: "POST",
      headers: { "content-type": "application/json" },
      body: JSON.stringify(validEnvelope({ status: "abandoned", rounds: 1 })),
    }),
  );
  const second = await POST(
    new Request("https://example.test/api/games", {
      method: "POST",
      headers: { "content-type": "application/json" },
      body: JSON.stringify(validEnvelope({ status: "finished", rounds: 6 })),
    }),
  );
  assert.equal(first.status, 200);
  assert.equal(second.status, 200);
  assert.equal(puts.length, 2);
  assert.equal(puts[0]!.pathname, puts[1]!.pathname);
  assert.equal(JSON.parse(puts[1]!.body).status, "finished");
});

test("POST rejects a bad id", async () => {
  const { store, puts } = mockStore();
  const { POST } = createHandlers(store);
  for (const id of ["short", "has space!!", "a".repeat(65), "../escape", ""]) {
    const res = await POST(
      new Request("https://example.test/api/games", {
        method: "POST",
        headers: { "content-type": "application/json" },
        body: JSON.stringify(validEnvelope({ id })),
      }),
    );
    noStore(res);
    assert.equal(res.status, 400, id);
  }
  assert.equal(puts.length, 0);
});

test("POST rejects a body over 1 MB with 413", async () => {
  const { store, puts } = mockStore();
  const { POST } = createHandlers(store);
  const res = await POST(
    new Request("https://example.test/api/games", {
      method: "POST",
      headers: { "content-type": "application/json" },
      body: "x".repeat(MAX_BODY + 1),
    }),
  );
  noStore(res);
  assert.equal(res.status, 413);
  assert.equal(puts.length, 0);
});

test("POST rejects invalid JSON with 400", async () => {
  const { store, puts } = mockStore();
  const { POST } = createHandlers(store);
  const res = await POST(
    new Request("https://example.test/api/games", {
      method: "POST",
      headers: { "content-type": "application/json" },
      body: "{not json",
    }),
  );
  noStore(res);
  assert.equal(res.status, 400);
  assert.equal(puts.length, 0);
});

test("POST rejects missing and invalid envelope fields", async () => {
  const { store, puts } = mockStore();
  const { POST } = createHandlers(store);
  const bad: unknown[] = [
    validEnvelope({ v: 2 }),
    validEnvelope({ mode: "hotseat" }),
    validEnvelope({ status: "running" }),
    validEnvelope({ record: null }),
    validEnvelope({ engineVersion: 1 }),
    { ...validEnvelope(), record: undefined },
    { v: 1, id: "gameid01" },
  ];
  for (const body of bad) {
    const payload = { ...(body as Record<string, unknown>) };
    if ((body as { record?: unknown }).record === undefined) delete payload.record;
    const res = await POST(
      new Request("https://example.test/api/games", {
        method: "POST",
        headers: { "content-type": "application/json" },
        body: JSON.stringify(payload),
      }),
    );
    noStore(res);
    assert.equal(res.status, 400, JSON.stringify(payload).slice(0, 80));
  }
  assert.equal(puts.length, 0);
});

test("POST accepts optional search and keeps envelopes without it", async () => {
  const { store, puts } = mockStore();
  const { POST } = createHandlers(store);
  const without = await POST(
    new Request("https://example.test/api/games", {
      method: "POST",
      headers: { "content-type": "application/json" },
      body: JSON.stringify(validEnvelope({ id: "nosearch" })),
    }),
  );
  assert.equal(without.status, 200);
  const stored = JSON.parse(puts[0]!.body) as Record<string, unknown>;
  assert.equal(stored.search, undefined);
  const withSearch = await POST(
    new Request("https://example.test/api/games", {
      method: "POST",
      headers: { "content-type": "application/json" },
      body: JSON.stringify(
        validEnvelope({
          id: "withsrch1",
          search: {
            cores: 8,
            isolated: true,
            plans: [{ round: 1, ms: 1800, mode: "par", helpers: 6, top2: true, failCount: 0 }],
          },
        }),
      ),
    }),
  );
  assert.equal(withSearch.status, 200);
  const stored2 = JSON.parse(puts[1]!.body) as { search: { cores: number; plans: unknown[] } };
  assert.equal(stored2.search.cores, 8);
  assert.equal(stored2.search.plans.length, 1);
  const bad = await POST(
    new Request("https://example.test/api/games", {
      method: "POST",
      headers: { "content-type": "application/json" },
      body: JSON.stringify(validEnvelope({ id: "badsearc", search: { cores: 8 } })),
    }),
  );
  assert.equal(bad.status, 400);
});

test("POST allows null for backfill-unknown fields", async () => {
  const { store, puts } = mockStore();
  const { POST } = createHandlers(store);
  const res = await POST(
    new Request("https://example.test/api/games", {
      method: "POST",
      headers: { "content-type": "application/json" },
      body: JSON.stringify(
        validEnvelope({
          startedAt: null,
          humanSide: null,
          botSide: null,
          botPolicy: null,
          deckInfo: null,
          undoCount: null,
          startedFrom: null,
          showBotHandUsed: null,
        }),
      ),
    }),
  );
  assert.equal(res.status, 200);
  assert.equal(puts.length, 1);
});

test("GET list is newest first across pages and omits record", async () => {
  const t1 = new Date("2026-01-01T00:00:00.000Z");
  const t2 = new Date("2026-01-02T00:00:00.000Z");
  const t3 = new Date("2026-01-03T00:00:00.000Z");
  const files = new Map<string, Stored>([
    [
      "games/preview/oldergm1.json",
      { body: JSON.stringify(validEnvelope({ id: "oldergm1", rounds: 1 })), uploadedAt: t1 },
    ],
    [
      "games/preview/midgame2.json",
      { body: JSON.stringify(validEnvelope({ id: "midgame2", rounds: 2 })), uploadedAt: t2 },
    ],
    [
      "games/preview/newestg3.json",
      { body: JSON.stringify(validEnvelope({ id: "newestg3", rounds: 3 })), uploadedAt: t3 },
    ],
  ]);
  const blob = (id: string, uploadedAt: Date): ListBlobResultBlob => ({
    url: `https://blob.test/games/preview/${id}.json`,
    downloadUrl: `https://blob.test/games/preview/${id}.json?download=1`,
    pathname: `games/preview/${id}.json`,
    size: 1,
    uploadedAt,
    etag: "etag",
  });
  const { store, lists, gets } = mockStore({
    files,
    pages: [[blob("oldergm1", t1), blob("midgame2", t2)], [blob("newestg3", t3)]],
  });
  const { GET } = createHandlers(store);
  const res = await GET(new Request("https://example.test/api/games?limit=2"));
  noStore(res);
  assert.equal(res.status, 200);
  assert.equal(lists.length, 2);
  const body = (await res.json()) as { games: Record<string, unknown>[] };
  assert.equal(body.games.length, 2);
  assert.deepEqual(
    body.games.map((g) => g.id),
    ["newestg3", "midgame2"],
  );
  for (const g of body.games) {
    assert.equal("record" in g, false);
    assert.equal(g.mode, "vs-bot");
  }
  for (const call of gets) {
    assert.equal(call.opts.access, "private");
    assert.equal(call.opts.useCache, false);
  }
});

test("GET list defaults to 20 and caps at 100", async () => {
  const files = new Map<string, Stored>();
  const blobs: ListBlobResultBlob[] = [];
  for (let i = 0; i < 120; i++) {
    const id = `game${String(i).padStart(4, "0")}x`;
    const uploadedAt = new Date(Date.UTC(2026, 0, 1, 0, 0, i));
    const pathname = `games/preview/${id}.json`;
    files.set(pathname, {
      body: JSON.stringify(validEnvelope({ id, rounds: i })),
      uploadedAt,
    });
    blobs.push({
      url: `https://blob.test/${pathname}`,
      downloadUrl: `https://blob.test/${pathname}?download=1`,
      pathname,
      size: 1,
      uploadedAt,
      etag: "etag",
    });
  }
  const { store } = mockStore({ files, pages: [blobs] });
  const { GET } = createHandlers(store);
  const def = await GET(new Request("https://example.test/api/games"));
  const defBody = (await def.json()) as { games: { id: string }[] };
  assert.equal(defBody.games.length, 20);
  assert.equal(defBody.games[0]!.id, "game0119x");

  const capped = await GET(new Request("https://example.test/api/games?limit=1000"));
  const capBody = (await capped.json()) as { games: { id: string }[] };
  assert.equal(capBody.games.length, 100);
});

test("GET by id returns the full envelope", async () => {
  const env = validEnvelope({ id: "fullgame", rounds: 4 });
  const files = new Map<string, Stored>([
    ["games/preview/fullgame.json", { body: JSON.stringify({ ...env, receivedAt: "2026-01-02T00:00:00.000Z" }), uploadedAt: new Date() }],
  ]);
  const { store, gets } = mockStore({ files });
  const { GET } = createHandlers(store);
  const res = await GET(new Request("https://example.test/api/games?id=fullgame"));
  noStore(res);
  assert.equal(res.status, 200);
  const body = (await res.json()) as Record<string, unknown>;
  assert.equal(body.id, "fullgame");
  assert.ok(body.record);
  assert.equal(gets[0]!.pathname, "games/preview/fullgame.json");
  assert.equal(gets[0]!.opts.access, "private");
  assert.equal(gets[0]!.opts.useCache, false);
});

test("GET by id is 404 when missing", async () => {
  const { store } = mockStore();
  const { GET } = createHandlers(store);
  const res = await GET(new Request("https://example.test/api/games?id=missing1"));
  noStore(res);
  assert.equal(res.status, 404);
});

test("GET by id rejects a bad id with 400", async () => {
  const { store } = mockStore();
  const { GET } = createHandlers(store);
  const res = await GET(new Request("https://example.test/api/games?id=bad"));
  noStore(res);
  assert.equal(res.status, 400);
});

test("storage error on POST is 502 with a generic message and no secrets in logs", async () => {
  const errSpy = mock.method(console, "error", () => {});
  const { store } = mockStore({ fail: "put" });
  const { POST } = createHandlers(store);
  const res = await POST(
    new Request("https://example.test/api/games", {
      method: "POST",
      headers: { "content-type": "application/json" },
      body: JSON.stringify(validEnvelope()),
    }),
  );
  noStore(res);
  assert.equal(res.status, 502);
  const body = (await res.json()) as { error: string };
  assert.equal(typeof body.error, "string");
  assert.ok(!body.error.toLowerCase().includes("secret"));
  assert.ok(!body.error.includes("token="));
  const logged = errSpy.mock.calls.map((c) => c.arguments.map(String).join(" ")).join("\n");
  assert.ok(!logged.includes("SECRET"));
  assert.ok(!logged.includes("token="));
  errSpy.mock.restore();
});

test("storage error on GET list is 502", async () => {
  const errSpy = mock.method(console, "error", () => {});
  const { store } = mockStore({ fail: "list" });
  const { GET } = createHandlers(store);
  const res = await GET(new Request("https://example.test/api/games"));
  noStore(res);
  assert.equal(res.status, 502);
  errSpy.mock.restore();
});
