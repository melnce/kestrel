import assert from "node:assert/strict";
import { test } from "node:test";
import { createHandlers, parseLog, scrub, summarize, type BlobStore } from "../api/matches.ts";

const LOG = [
  { t: "match", logId: "Chris Q_vs_Bear_1", queue: "Ranked", localSeat: 1, players: [
    { seat: 0, name: "Bear", playerId: 778899, commanderId: "H0008", rank: "Mythic", commander: { key: "H0008", name: "Three Little Pigs" } },
    { seat: 1, name: "Chris Q", playerId: "acc-4711", rank: "Mythic", commander: { key: "H0002", name: "Legion" },
      deck: { name: "Zombies", cards: [{ key: "C00065_MB_V00000" }, { key: "C00012_SB_V00001" }, { key: "C00042_SC_V00000" }, { key: "Tower" }] } } ] },
  { t: "mulligan", seat: 1, cards: [{ id: 31, base: "C00012_SB", name: "Freeze" }] },
  { t: "phase", round: 1, phase: "round_begin", hand: [4, 4] },
  { t: "summon", seat: 0, card: { id: 40, base: "C00200_MB", name: "Little Pig" }, from: "created" },
  { t: "location", index: 0, key: "LN0011", name: "Sherwood Forest" },
  { t: "summon", seat: 0, card: { id: 41, base: "C00041_MB", name: "Zombie" }, from: "created" },
  { t: "phase", round: 1, phase: "placement", hand: [5, 5], mana: [2, 2] },
  { t: "reveal", seat: 0, card: { id: 3, base: "C00100_MB", name: "Bear" }, pos: { location: 0, space: 1 } },
  { t: "phase", round: 2 },
  { t: "reveal", seat: 0, card: { id: 4, key: "C00100_MB_V00002", name: "Bear" } },
  { t: "emote", seat: 1, key: "hi", text: "Chris Q says hi" },
  { t: "end", utc: "2026-12-29T15:00:00Z", outcome: "Win", reason: "Concede", round: 2 },
  { t: "result", player: "acc-4711", vp: { before: 42, after: 48 } },
].map((e) => JSON.stringify(e)).join("\r\n") + "\r\n";

function memoryStore(fail = false): { store: BlobStore; files: Map<string, string> } {
  const files = new Map<string, string>();
  const store = {
    put: async (p: string, body: string) => {
      if (fail) throw new Error("down");
      files.set(p, body);
      return {};
    },
    list: async () => ({ blobs: [...files.keys()].map((pathname, i) => ({ pathname, uploadedAt: new Date(i) })), hasMore: false }),
    get: async (p: string) => {
      const body = files.get(p);
      return body === undefined ? null : { statusCode: 200, stream: new Response(body).body };
    },
  } as unknown as BlobStore;
  return { store, files };
}
const post = (body: string) => new Request("https://x/api/matches", { method: "POST", body });
const fetchUrl = (q: string) => new Request(`https://x/api/matches${q}`);

test("names and ids are gone, cards with the same name stay", () => {
  const events = scrub(parseLog(LOG)!);
  const text = JSON.stringify(events);
  for (const secret of ["Chris Q", "acc-4711", "778899"]) assert.ok(!text.includes(secret), secret);
  const players = events[0].players as { name: string; commander: { name: string } }[];
  assert.equal(players[0].name, "player0");
  assert.equal(players[0].commander.name, "Three Little Pigs");
  assert.equal((players[0].commander as { key?: string }).key, "H0008");
  assert.equal((events[7].card as { name: string }).name, "Bear");
  assert.equal(events[10].text, "player1 says hi");
});

test("summary", () => {
  const s = summarize(scrub(parseLog(LOG)!));
  assert.deepEqual(s.avatars, ["Three Little Pigs", "Legion"]);
  assert.equal(s.oppLegendary, "C00046_MC");
  assert.equal(s.myLegendary, "C00042_SC");
  assert.equal(s.oppStartedWithExtraCard, false);
  assert.deepEqual(s.myCards, ["C00065_MB", "C00012_SB", "C00042_SC"]);
  assert.deepEqual(s.oppRevealed, ["C00100_MB"]);
  assert.equal(s.myDeck, "Zombies");
  assert.deepEqual([s.queue, s.outcome, s.reason, s.rounds, s.complete], ["Ranked", "Win", "Concede", 2, true]);
});

test("post, repeat, list and read", async () => {
  const { store, files } = memoryStore();
  const h = createHandlers(store);
  const first = await (await h.POST(post(LOG))).json() as { id: string };
  await h.POST(post(LOG));
  assert.equal(files.size, 1);
  assert.ok(!([...files.values()][0].includes("Chris Q")));
  const listed = await (await h.GET(fetchUrl("?limit=5"))).json() as { total: number; matches: Record<string, unknown>[] };
  assert.equal(listed.total, 1);
  assert.equal(listed.matches[0].id, first.id);
  assert.ok(!("events" in listed.matches[0]));
  const full = await (await h.GET(fetchUrl(`?id=${first.id}`))).json() as { events: unknown[] };
  assert.equal(full.events.length, 13);
});

test("a log cut off in its last line is kept, marked incomplete", async () => {
  const cut = LOG.split("\r\n").slice(0, 4).join("\n") + '\n{"t":"rev';
  const events = parseLog(cut)!;
  assert.equal(events.length, 4);
  assert.equal(summarize(events).complete, false);
});

test("rejects bad input", async () => {
  const h = createHandlers(memoryStore().store);
  for (const bad of ["", "hello", "{}", '{"t":"match"}', '{"t":"match","localSeat":1}\nxx\n{"t":"end"}']) {
    assert.equal((await h.POST(post(bad))).status, 400, bad);
  }
  assert.equal((await h.POST(post("x".repeat(4 * 1024 * 1024 + 1)))).status, 413);
  assert.equal((await h.GET(fetchUrl("?id=../x"))).status, 400);
  assert.equal((await h.GET(fetchUrl("?id=" + "a".repeat(24)))).status, 404);
  assert.equal((await h.GET(fetchUrl("?limit=0"))).status, 400);
  assert.equal((await createHandlers(memoryStore(true).store).POST(post(LOG))).status, 502);
});
