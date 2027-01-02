import { expect, test, type Page, type Route } from "@playwright/test";
import { AWAKE_SLICE_MS, HANG_MS, hangTick } from "../src/par.ts";
import { formatUploadOk, type SearchReport } from "../src/upload.ts";
import { boot, keepAll } from "./helpers.ts";

type Kestrel = {
  game: {
    snapshot: () => string;
    validate: (p: number, planJson: string) => number;
  };
  workerPlan: (
    snapshot: string,
    policy: string,
    player: number,
    seed: number,
    deckInfo: "open" | "closed",
  ) => Promise<string>;
  workerPlanDecision: (
    snapshot: string,
    policy: string,
    player: number,
    seed: number,
    deckInfo: "open" | "closed",
  ) => Promise<{
    plan: unknown;
    mix: unknown;
    pBits: number[];
    vBits: number;
  }>;
  Game: {
    new (
      seed: string,
      da: string,
      db: string,
    ): {
      snapshot: () => string;
      view: (v: number) => string;
      mulligan: (p: number, mask: number) => void;
      botMulligan: (policy: string, p: number, seed: number) => number;
      botPlan: (policy: string, p: number, seed: number) => string;
      resolve: (a: string, b: string) => string;
      free: () => void;
      setDeckInfo: (m: "open" | "closed") => void;
    };
  };
  catalog: {
    decks: { name: string; legendary: string; cards: string[] }[];
  };
  workerParStatus: () => Promise<{
    isolated: boolean;
    helpers: number;
    mode: string;
    opts: string;
    failCount: number;
    banned: boolean;
    batches: number;
    medianBatch: number;
    decisions: number;
  }>;
  workerKillHelper: () => Promise<void>;
};

type SearchDecision = {
  plan: unknown;
  mix: unknown;
  pBits: number[];
  vBits: number;
};

type Envelope = {
  search?: SearchReport;
};

async function collectSnaps(
  page: Page,
  want: number,
): Promise<{ snap: string; seed: number }[]> {
  return page.evaluate(async ({ want }) => {
    const k = (window as unknown as { __kestrel: Kestrel }).__kestrel;
    const cat = k.catalog;
    const deckJson = (d: (typeof cat.decks)[0]) =>
      JSON.stringify({ name: d.name, legendary: d.legendary, cards: d.cards });
    const da = deckJson(cat.decks.find((d) => d.name.toLowerCase().includes("pigs")) ?? cat.decks[0]!);
    const db = deckJson(
      cat.decks.find((d) => d.name.toLowerCase().includes("arthur")) ?? cat.decks[1] ?? cat.decks[0]!,
    );
    const snaps: { snap: string; seed: number }[] = [];
    let gameSeed = 5;
    const newGame = (s: number) => {
      const g = new k.Game(String(s), da, db);
      g.setDeckInfo("closed");
      for (let p = 0; p < 2; p++) {
        try {
          g.mulligan(p, g.botMulligan("greedy", p, s + p));
        } catch {
          g.mulligan(p, 0);
        }
      }
      return g;
    };
    let g = newGame(gameSeed);
    let rounds = 0;
    while (snaps.length < want) {
      const v = JSON.parse(g.view(0)) as { phase: string };
      if (v.phase !== "Plan" || rounds >= 6) {
        g.free();
        gameSeed += 2;
        rounds = 0;
        g = newGame(gameSeed);
        continue;
      }
      snaps.push({ snap: g.snapshot(), seed: gameSeed * 1000 + snaps.length });
      const pa = g.botPlan("greedy", 0, gameSeed * 1000 + snaps.length);
      const pb = g.botPlan("greedy", 1, gameSeed * 1000 + snaps.length + 9);
      g.resolve(pa, pb);
      rounds += 1;
    }
    g.free();
    return snaps;
  }, { want });
}

async function startVsBot(page: Page, seed: string): Promise<void> {
  await boot(page, { mode: "vs-bot" });
  await page.locator("#vsBotPolicy").selectOption("strongest");
  await page.locator("#humanSideSelect").selectOption("a");
  await page.locator("#seedInput").fill(seed);
  await page.locator("#startBtn").click();
  await keepAll(page);
  await expect(page.locator("#readyBtn")).toBeVisible({ timeout: 90_000 });
}

async function setHelpers(page: Page, n: number): Promise<void> {
  await page.evaluate((h) => {
    (window as unknown as { __kestrelHelpers?: number }).__kestrelHelpers = h;
  }, n);
}

async function planAndStatus(
  page: Page,
  snap: string,
  seed: number,
): Promise<{ opts: string; helpers: number; mode: string }> {
  return page.evaluate(
    async ({ snap, seed }) => {
      const k = (window as unknown as { __kestrel: Kestrel }).__kestrel;
      await k.workerPlan(snap, "strongest", 0, seed, "closed");
      const st = await k.workerParStatus();
      return { opts: st.opts, helpers: st.helpers, mode: st.mode };
    },
    { snap, seed },
  );
}

test("hangTick: a 60 s suspended gap does not count as hung", () => {
  const r = hangTick(0, 60_000, false);
  expect(r.hung).toBe(false);
  expect(r.awakeMs).toBe(AWAKE_SLICE_MS);
});

test("hangTick: 20 s awake without progress is hung", () => {
  let awake = 0;
  let hung = false;
  const steps = Math.ceil(HANG_MS / AWAKE_SLICE_MS);
  for (let i = 0; i < steps; i++) {
    const t = hangTick(awake, AWAKE_SLICE_MS, false);
    awake = t.awakeMs;
    hung = t.hung;
  }
  expect(hung).toBe(true);
  expect(awake).toBeGreaterThanOrEqual(HANG_MS);
});

test("hangTick: slow but steady progress for 60 s is not hung", () => {
  let awake = 0;
  let hung = false;
  for (let i = 0; i < 300; i++) {
    const t = hangTick(awake, AWAKE_SLICE_MS, true);
    awake = t.awakeMs;
    hung = t.hung;
  }
  expect(hung).toBe(false);
  expect(awake).toBe(0);
});

test("formatUploadOk: all vs some full-search moves", () => {
  const all: SearchReport = {
    cores: 8,
    isolated: true,
    plans: Array.from({ length: 9 }, (_, i) => ({
      round: i + 1,
      ms: 1800,
      mode: "par" as const,
      helpers: 6,
      top2: true,
      failCount: 0,
    })),
  };
  expect(formatUploadOk(all)).toBe(
    "Game uploaded. Bot: full search on all 9 moves, 1.8 s on average, 6 helpers",
  );
  const mixed = {
    ...all,
    plans: all.plans.map((p, i) => ({ ...p, top2: i < 7 })),
  };
  expect(formatUploadOk(mixed)).toBe(
    "Game uploaded. Bot: full search on 7 of 9 moves, 1.8 s on average, 6 helpers",
  );
  expect(formatUploadOk(undefined)).toBe("Game uploaded");
});

test("default top2 with 0, 2, 4 helpers and a non-isolated page; ?top2=0 never", async ({
  page,
}) => {
  test.setTimeout(600_000);
  const logs: string[] = [];
  page.on("console", (msg) => logs.push(`${msg.type()}: ${msg.text()}`));
  await boot(page);
  const snaps = await collectSnaps(page, 1);
  const snap = snaps[0]!.snap;
  const seed = snaps[0]!.seed;

  await setHelpers(page, 0);
  const zero = await planAndStatus(page, snap, seed);
  expect(zero, logs.join("\n")).toMatchObject({ helpers: 0, mode: "inline" });
  expect(zero.opts, "0 helpers default").toContain("top2=6,top2w=128,top2sw=1");

  await setHelpers(page, 2);
  const two = await planAndStatus(page, snap, seed + 1);
  expect(two.helpers).toBe(2);
  expect(two.opts, "2 helpers default").toContain("top2=6,top2w=128,top2sw=1");

  await setHelpers(page, 4);
  const four = await planAndStatus(page, snap, seed + 2);
  expect(four, logs.join("\n")).toMatchObject({ helpers: 4, mode: "par" });
  expect(four.opts, "4 helpers default").toContain("top2=6,top2w=128,top2sw=1");

  await page.evaluate(() => {
    const u = new URL(location.href);
    u.searchParams.set("par", "0");
    history.replaceState(null, "", u);
  });
  await setHelpers(page, 4);
  const isolatedOff = await planAndStatus(page, snap, seed + 3);
  expect(isolatedOff.helpers).toBe(0);
  expect(isolatedOff.mode).toBe("inline");
  expect(isolatedOff.opts, "non-isolated / ?par=0").toContain("top2=6,top2w=128,top2sw=1");

  await page.evaluate(() => {
    const u = new URL(location.href);
    u.searchParams.delete("par");
    u.searchParams.set("top2", "0");
    history.replaceState(null, "", u);
  });
  await setHelpers(page, 4);
  const off = await planAndStatus(page, snap, seed + 4);
  expect(off.helpers).toBe(4);
  expect(off.opts, "?top2=0").not.toContain("top2=");
});

test("default options mix/value is identical with 0, 2, and 4 helpers", async ({ page }) => {
  test.setTimeout(900_000);
  const logs: string[] = [];
  page.on("console", (msg) => logs.push(`${msg.type()}: ${msg.text()}`));
  await boot(page);
  const want = 6;
  const snaps = await collectSnaps(page, want);
  expect(snaps.length).toBe(want);
  const helpers = [0, 2, 4];
  const byH: Record<number, SearchDecision[]> = {};
  const statuses: Record<number, { helpers: number; mode: string; opts: string }> = {};
  for (const h of helpers) {
    await setHelpers(page, h);
    const decs: SearchDecision[] = [];
    for (const s of snaps) {
      const d = await page.evaluate(
        async ({ snap, seed }) => {
          const k = (window as unknown as { __kestrel: Kestrel }).__kestrel;
          return k.workerPlanDecision(snap, "strongest", 0, seed, "closed");
        },
        { snap: s.snap, seed: s.seed },
      );
      decs.push(d);
    }
    byH[h] = decs;
    statuses[h] = await page.evaluate(async () => {
      const k = (window as unknown as { __kestrel: Kestrel }).__kestrel;
      const st = await k.workerParStatus();
      return { helpers: st.helpers, mode: st.mode, opts: st.opts };
    });
  }
  expect(statuses[0], logs.join("\n")).toMatchObject({ helpers: 0, mode: "inline" });
  expect(statuses[2], logs.join("\n")).toMatchObject({ helpers: 2, mode: "par" });
  expect(statuses[4], logs.join("\n")).toMatchObject({ helpers: 4, mode: "par" });
  for (const h of helpers) {
    expect(statuses[h]!.opts, `helpers=${h}`).toContain("top2=6,top2w=128,top2sw=1");
  }
  const inline = byH[0]!;
  expect(inline.length).toBe(want);
  for (const h of [2, 4]) {
    const got = byH[h]!;
    expect(got.length, `helpers=${h}`).toBe(want);
    for (let i = 0; i < want; i++) {
      expect(got[i]!.plan, `helpers=${h} decision ${i} plan`).toEqual(inline[i]!.plan);
      expect(got[i]!.mix, `helpers=${h} decision ${i} mix`).toEqual(inline[i]!.mix);
      expect(got[i]!.pBits, `helpers=${h} decision ${i} pBits`).toEqual(inline[i]!.pBits);
      expect(got[i]!.vBits, `helpers=${h} decision ${i} vBits`).toEqual(inline[i]!.vBits);
    }
  }
});

test("killing a helper mid-decision still yields a legal move", async ({ page }) => {
  test.setTimeout(300_000);
  await startVsBot(page, "8");
  await setHelpers(page, 2);
  const snap = await page.evaluate(() => {
    const g = (window as unknown as { __kestrel: { game: { snapshot: () => string } } }).__kestrel
      .game;
    return g.snapshot();
  });
  const plan = await page.evaluate(async (snap) => {
    const k = (window as unknown as { __kestrel: Kestrel }).__kestrel;
    const pending = k.workerPlan(snap, "strongest", 0, 9001, "closed");
    await new Promise((r) => setTimeout(r, 80));
    await k.workerKillHelper();
    return pending;
  }, snap);
  const legal = await page.evaluate(
    ({ plan }) => {
      const k = (window as unknown as { __kestrel: Kestrel }).__kestrel;
      return k.game.validate(0, plan);
    },
    { plan },
  );
  expect(JSON.parse(plan)).toEqual(expect.any(Array));
  expect(legal).toBe(-1);
});

test("hung helper still completes with top2; after 5 inline the pool is used again", async ({
  page,
}) => {
  test.setTimeout(900_000);
  await startVsBot(page, "5");
  const snap = await page.evaluate(() => {
    const g = (window as unknown as { __kestrel: { game: { snapshot: () => string } } }).__kestrel
      .game;
    return g.snapshot();
  });
  const hangMs = 400;
  const hung = await page.evaluate(
    async ({ snap, hangMs }) => {
      const w = window as unknown as {
        __kestrel: Kestrel;
        __kestrelHelpers?: number;
        __kestrelHangWorlds?: boolean;
        __kestrelHangMs?: number;
      };
      w.__kestrelHelpers = 2;
      w.__kestrelHangMs = hangMs;
      w.__kestrelHangWorlds = true;
      const t0 = performance.now();
      await w.__kestrel.workerPlan(snap, "strongest", 0, 4242, "closed");
      const dt = performance.now() - t0;
      const st = await w.__kestrel.workerParStatus();
      w.__kestrelHangWorlds = false;
      return { dt, opts: st.opts, mode: st.mode, failCount: st.failCount };
    },
    { snap, hangMs },
  );
  expect(hung.opts).toContain("top2=6,top2w=128,top2sw=1");
  expect(hung.dt).toBeGreaterThan(hangMs - 100);
  expect(hung.dt).toBeLessThan(hangMs + 180_000);

  const afterTwo = await page.evaluate(async (snap) => {
    const w = window as unknown as {
      __kestrel: Kestrel;
      __kestrelHelpers?: number;
      __kestrelFailWorlds?: boolean;
      __kestrelHangWorlds?: boolean;
      __kestrelHangMs?: number;
    };
    w.__kestrelHelpers = 2;
    w.__kestrelHangWorlds = false;
    w.__kestrelHangMs = 400;
    w.__kestrelFailWorlds = true;
    await w.__kestrel.workerPlan(snap, "strongest", 0, 4243, "closed");
    const st = await w.__kestrel.workerParStatus();
    return { failCount: st.failCount, banned: st.banned, opts: st.opts };
  }, snap);
  expect(afterTwo.failCount).toBeGreaterThanOrEqual(2);
  expect(afterTwo.opts).toContain("top2=6,top2w=128,top2sw=1");

  const cooldown = await page.evaluate(async (snap) => {
    const w = window as unknown as {
      __kestrel: Kestrel;
      __kestrelHelpers?: number;
      __kestrelFailWorlds?: boolean;
      __kestrelHangMs?: number;
    };
    w.__kestrelFailWorlds = false;
    w.__kestrelHelpers = 2;
    w.__kestrelHangMs = 400;
    const modes: string[] = [];
    for (let i = 0; i < 5; i++) {
      await w.__kestrel.workerPlan(snap, "strongest", 0, 5000 + i, "closed");
      const st = await w.__kestrel.workerParStatus();
      modes.push(st.mode);
    }
    await w.__kestrel.workerPlan(snap, "strongest", 0, 6000, "closed");
    const st = await w.__kestrel.workerParStatus();
    return { modes, retry: { mode: st.mode, helpers: st.helpers, opts: st.opts, banned: st.banned } };
  }, snap);
  expect(cooldown.modes.every((m) => m === "inline")).toBe(true);
  expect(cooldown.retry.mode).toBe("par");
  expect(cooldown.retry.helpers).toBe(2);
  expect(cooldown.retry.opts).toContain("top2=6,top2w=128,top2sw=1");
  expect(cooldown.retry.banned).toBe(false);
});

test("finished vs-bot game uploads search and the status line shows it; ?top2=0 is honest", async ({
  page,
}) => {
  test.setTimeout(600_000);
  await page.addInitScript(() => {
    localStorage.setItem("kestrel.uploadUrl", "/api/games");
  });
  const posts: Envelope[] = [];
  await page.route("**/api/games", async (route: Route) => {
    const req = route.request();
    if (req.method() !== "POST") {
      await route.fulfill({ status: 404, body: "no" });
      return;
    }
    posts.push(JSON.parse(req.postData() ?? "null") as Envelope);
    await route.fulfill({
      status: 200,
      contentType: "application/json",
      headers: { "Cache-Control": "no-store" },
      body: JSON.stringify({ ok: true, id: "x" }),
    });
  });
  await boot(page);
  await page.evaluate(() => {
    const u = new URL(location.href);
    u.searchParams.set("top2", "0");
    history.replaceState(null, "", u);
  });
  await page.locator("#modeSelect").selectOption("vs-bot");
  await page.locator("#vsBotPolicy").selectOption("strongest");
  await page.locator("#humanSideSelect").selectOption("a");
  await page.locator("#seedInput").fill("3");
  await page.locator("#startBtn").click();
  await keepAll(page);
  for (let i = 0; i < 40; i++) {
    if (await page.locator("#outcomeScreen").isVisible()) break;
    if (await page.locator("#keepAllBtn").isVisible()) {
      await page.locator("#keepAllBtn").click();
      continue;
    }
    if (await page.locator("#readyBtn").isVisible()) {
      await page.locator("#readyBtn").click();
      await expect(page.locator("#botThinking")).toBeHidden({ timeout: 60_000 });
      continue;
    }
    if (await page.locator("#revealSkip").isEnabled()) {
      await page.locator("#revealSkip").click();
      continue;
    }
    await page.waitForTimeout(100);
  }
  await expect(page.locator("#outcomeScreen")).toBeVisible({ timeout: 5_000 });
  await expect.poll(() => posts.length, { timeout: 15_000 }).toBe(1);
  const search = posts[0]!.search;
  expect(search).toBeTruthy();
  expect(search!.plans.length).toBeGreaterThanOrEqual(1);
  expect(search!.plans.every((p) => p.top2 === false)).toBe(true);
  expect(typeof search!.cores).toBe("number");
  expect(typeof search!.isolated).toBe("boolean");
  const n = search!.plans.length;
  const status = await page.locator("#uploadStatus").textContent();
  expect(status).toContain("Game uploaded");
  expect(status).toContain(`full search on 0 of ${n} moves`);
  expect(status).toMatch(/\d+ helpers/);
});
