import { expect, test, type Page } from "@playwright/test";
import { parseParFlags } from "../src/par.ts";
import { boot } from "./helpers.ts";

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
    leafJobs: number;
    omJobs: number;
    omMs: number;
  }>;
};

type SearchDecision = {
  plan: unknown;
  mix: unknown;
  pBits: number[];
  vBits: number;
};

const OPPM_POLICY =
  "matrix@oracle=1,worlds=2,cands=8,anchors=4,mutate=2,oppm=60,oppw=1,oppc=4";

test("parseParFlags reads ?oppm= in 0..=100", () => {
  expect(parseParFlags("").oppm).toBeUndefined();
  expect(parseParFlags("?oppm=60").oppm).toBe(60);
  expect(parseParFlags("?oppm=0").oppm).toBe(0);
  expect(parseParFlags("?oppm=100").oppm).toBe(100);
  expect(parseParFlags("?oppm=101").oppm).toBeUndefined();
  expect(parseParFlags("?oppm=-1").oppm).toBeUndefined();
});

test("parseParFlags reads ?omown= as 0 or 1", () => {
  expect(parseParFlags("").omown).toBeUndefined();
  expect(parseParFlags("?omown=1").omown).toBe(1);
  expect(parseParFlags("?omown=0").omown).toBe(0);
  expect(parseParFlags("?omown=2").omown).toBeUndefined();
  expect(parseParFlags("?omown=-1").omown).toBeUndefined();
});

test("parseParFlags reads ?lean= as 0 or 1", () => {
  expect(parseParFlags("").lean).toBeUndefined();
  expect(parseParFlags("?lean=1").lean).toBe(1);
  expect(parseParFlags("?lean=0").lean).toBe(0);
  expect(parseParFlags("?lean=2").lean).toBeUndefined();
  expect(parseParFlags("?lean=-1").lean).toBeUndefined();
});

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

async function collectMidgameSnap(
  page: Page,
): Promise<{ snap: string; seed: number; round: number }> {
  return page.evaluate(async () => {
    const k = (window as unknown as { __kestrel: Kestrel }).__kestrel;
    const cat = k.catalog;
    const deckJson = (d: (typeof cat.decks)[0]) =>
      JSON.stringify({ name: d.name, legendary: d.legendary, cards: d.cards });
    const da = deckJson(cat.decks.find((d) => d.name.toLowerCase().includes("pigs")) ?? cat.decks[0]!);
    const db = deckJson(
      cat.decks.find((d) => d.name.toLowerCase().includes("arthur")) ?? cat.decks[1] ?? cat.decks[0]!,
    );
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
    for (let gameSeed = 11; gameSeed < 80; gameSeed += 2) {
      const g = newGame(gameSeed);
      let steps = 0;
      while (steps < 10) {
        const v = JSON.parse(g.view(0)) as { phase: string; round: number };
        if (v.phase !== "Plan") break;
        if (v.round >= 3) {
          const out = { snap: g.snapshot(), seed: gameSeed * 1000 + v.round, round: v.round };
          g.free();
          return out;
        }
        const pa = g.botPlan("greedy", 0, gameSeed * 1000 + steps);
        const pb = g.botPlan("greedy", 1, gameSeed * 1000 + steps + 9);
        g.resolve(pa, pb);
        steps += 1;
      }
      g.free();
    }
    throw new Error("no mid-round Plan snapshot");
  });
}

async function setHelpers(page: Page, n: number): Promise<void> {
  await page.evaluate((h) => {
    (window as unknown as { __kestrelHelpers?: number }).__kestrelHelpers = h;
  }, n);
}

async function setOppm(page: Page, p: number): Promise<void> {
  await page.evaluate((oppm) => {
    (window as unknown as { __kestrelOppm?: number }).__kestrelOppm = oppm;
  }, p);
}

async function setOmown(page: Page, v: number): Promise<void> {
  await page.evaluate((omown) => {
    (window as unknown as { __kestrelOmown?: number }).__kestrelOmown = omown;
  }, v);
}

test("oppm mix/value is identical with 0, 2, 4, and 8 helpers", async ({ page }) => {
  test.setTimeout(300_000);
  const logs: string[] = [];
  page.on("console", (msg) => logs.push(`${msg.type()}: ${msg.text()}`));
  await boot(page);
  const want = 2;
  const snaps = await collectSnaps(page, want);
  expect(snaps.length).toBe(want);
  const helpers = [0, 2, 4, 8];
  const byH: Record<number, SearchDecision[]> = {};
  const statuses: Record<number, { helpers: number; mode: string; omJobs: number }> = {};
  for (const h of helpers) {
    await setHelpers(page, h);
    const decs: SearchDecision[] = [];
    for (const s of snaps) {
      const d = await page.evaluate(
        async ({ snap, seed, policy }) => {
          const k = (window as unknown as { __kestrel: Kestrel }).__kestrel;
          return k.workerPlanDecision(snap, policy, 0, seed, "closed");
        },
        { snap: s.snap, seed: s.seed, policy: OPPM_POLICY },
      );
      decs.push(d);
    }
    byH[h] = decs;
    statuses[h] = await page.evaluate(async () => {
      const k = (window as unknown as { __kestrel: Kestrel }).__kestrel;
      const st = await k.workerParStatus();
      return { helpers: st.helpers, mode: st.mode, omJobs: st.omJobs };
    });
  }
  expect(statuses[0], logs.join("\n")).toMatchObject({ helpers: 0, mode: "inline" });
  expect(statuses[2], logs.join("\n")).toMatchObject({ helpers: 2, mode: "par" });
  expect(statuses[4], logs.join("\n")).toMatchObject({ helpers: 4, mode: "par" });
  expect(statuses[8], logs.join("\n")).toMatchObject({ helpers: 8, mode: "par" });
  for (const h of helpers) {
    expect(statuses[h]!.omJobs, `helpers=${h} omJobs`).toBeGreaterThan(0);
  }
  const inline = byH[0]!;
  expect(inline.length).toBe(want);
  for (const h of [2, 4, 8]) {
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

test("strongest+oppm=100 mix/value is identical with 0 and 4 helpers on a mid-round snapshot", async ({
  page,
}) => {
  test.setTimeout(420_000);
  const logs: string[] = [];
  page.on("console", (msg) => logs.push(`${msg.type()}: ${msg.text()}`));
  await boot(page);
  const mid = await collectMidgameSnap(page);
  expect(mid.round, "need a middle round").toBeGreaterThanOrEqual(3);
  await setOppm(page, 100);
  const byH: Record<number, SearchDecision> = {};
  const statuses: Record<
    number,
    { helpers: number; mode: string; opts: string; omJobs: number; leafJobs: number }
  > = {};
  for (const h of [0, 4]) {
    await setHelpers(page, h);
    byH[h] = await page.evaluate(
      async ({ snap, seed }) => {
        const k = (window as unknown as { __kestrel: Kestrel }).__kestrel;
        return k.workerPlanDecision(snap, "strongest", 0, seed, "closed");
      },
      { snap: mid.snap, seed: mid.seed },
    );
    statuses[h] = await page.evaluate(async () => {
      const k = (window as unknown as { __kestrel: Kestrel }).__kestrel;
      const st = await k.workerParStatus();
      return {
        helpers: st.helpers,
        mode: st.mode,
        opts: st.opts,
        omJobs: st.omJobs,
        leafJobs: st.leafJobs,
      };
    });
  }
  expect(statuses[0], logs.join("\n")).toMatchObject({ helpers: 0, mode: "inline" });
  expect(statuses[4], logs.join("\n")).toMatchObject({ helpers: 4, mode: "par" });
  expect(statuses[4]!.opts).toContain("oppm=100");
  expect(statuses[4]!.opts).toContain("top2=6,top2w=128,top2sw=1");
  expect(statuses[4]!.opts).toContain("oppm=100");
  expect(statuses[4]!.omJobs, "helpers=4 omJobs").toBeGreaterThan(0);
  expect(statuses[4]!.leafJobs, "helpers=4 leafJobs").toBeGreaterThan(0);
  const inline = byH[0]!;
  const par = byH[4]!;
  expect(par.plan, "plan").toEqual(inline.plan);
  expect(par.mix, "mix").toEqual(inline.mix);
  expect(par.pBits, "pBits").toEqual(inline.pBits);
  expect(par.vBits, "vBits").toEqual(inline.vBits);
});

test("?oppm=60 replaces live oppm=100 instead of appending", async ({ page }) => {
  test.setTimeout(90_000);
  await boot(page);
  const snaps = await collectSnaps(page, 1);
  await setHelpers(page, 0);
  await page.evaluate(() => {
    const u = new URL(location.href);
    u.searchParams.set("oppm", "60");
    history.replaceState(null, "", u);
  });
  // A greedy plan still records `strongestOpts()` (with the query overlay)
  // without running the live matrix search.
  const st = await page.evaluate(
    async ({ snap, seed }) => {
      const k = (window as unknown as { __kestrel: Kestrel }).__kestrel;
      await k.workerPlan(snap, "greedy", 0, seed, "closed");
      return k.workerParStatus();
    },
    { snap: snaps[0]!.snap, seed: snaps[0]!.seed },
  );
  expect(st.opts).toContain("oppm=60");
  expect(st.opts).not.toContain("oppm=100");
  expect((st.opts.match(/oppm=/g) ?? []).length).toBe(1);
  expect(st.opts).toContain("top2=6,top2w=128,top2sw=1");
});

test("strongest+omown=1 mix/value is identical with 0 and 4 helpers on a mid-round snapshot", async ({
  page,
}) => {
  test.setTimeout(420_000);
  const logs: string[] = [];
  page.on("console", (msg) => logs.push(`${msg.type()}: ${msg.text()}`));
  await boot(page);
  const mid = await collectMidgameSnap(page);
  expect(mid.round, "need a middle round").toBeGreaterThanOrEqual(3);
  await setOmown(page, 1);
  const byH: Record<number, SearchDecision> = {};
  const statuses: Record<
    number,
    { helpers: number; mode: string; opts: string; omJobs: number; leafJobs: number }
  > = {};
  for (const h of [0, 4]) {
    await setHelpers(page, h);
    byH[h] = await page.evaluate(
      async ({ snap, seed }) => {
        const k = (window as unknown as { __kestrel: Kestrel }).__kestrel;
        return k.workerPlanDecision(snap, "strongest", 0, seed, "closed");
      },
      { snap: mid.snap, seed: mid.seed },
    );
    statuses[h] = await page.evaluate(async () => {
      const k = (window as unknown as { __kestrel: Kestrel }).__kestrel;
      const st = await k.workerParStatus();
      return {
        helpers: st.helpers,
        mode: st.mode,
        opts: st.opts,
        omJobs: st.omJobs,
        leafJobs: st.leafJobs,
      };
    });
  }
  expect(statuses[0], logs.join("\n")).toMatchObject({ helpers: 0, mode: "inline" });
  expect(statuses[4], logs.join("\n")).toMatchObject({ helpers: 4, mode: "par" });
  expect(statuses[4]!.opts).toContain("oppm=100");
  expect(statuses[4]!.opts).toContain("omown=1");
  expect(statuses[4]!.opts).toContain("top2=6,top2w=128,top2sw=1");
  expect(statuses[4]!.omJobs, "helpers=4 omJobs").toBeGreaterThan(0);
  expect(statuses[4]!.leafJobs, "helpers=4 leafJobs").toBeGreaterThan(0);
  const inline = byH[0]!;
  const par = byH[4]!;
  expect(par.plan, "plan").toEqual(inline.plan);
  expect(par.mix, "mix").toEqual(inline.mix);
  expect(par.pBits, "pBits").toEqual(inline.pBits);
  expect(par.vBits, "vBits").toEqual(inline.vBits);
});

test("?omown=1 does not duplicate live omown=1", async ({ page }) => {
  test.setTimeout(90_000);
  await boot(page);
  const snaps = await collectSnaps(page, 1);
  await setHelpers(page, 0);
  await page.evaluate(() => {
    const u = new URL(location.href);
    u.searchParams.set("omown", "1");
    history.replaceState(null, "", u);
  });
  const st = await page.evaluate(
    async ({ snap, seed }) => {
      const k = (window as unknown as { __kestrel: Kestrel }).__kestrel;
      await k.workerPlan(snap, "greedy", 0, seed, "closed");
      return k.workerParStatus();
    },
    { snap: snaps[0]!.snap, seed: snaps[0]!.seed },
  );
  expect(st.opts).toContain("omown=1");
  expect((st.opts.match(/omown=/g) ?? []).length).toBe(1);
  expect(st.opts).toContain("oppm=100");
});

test("?omown=0 plays without omown=", async ({ page }) => {
  test.setTimeout(90_000);
  await boot(page);
  const snaps = await collectSnaps(page, 1);
  await setHelpers(page, 0);
  await page.evaluate(() => {
    const u = new URL(location.href);
    u.searchParams.set("omown", "0");
    history.replaceState(null, "", u);
  });
  const st = await page.evaluate(
    async ({ snap, seed }) => {
      const k = (window as unknown as { __kestrel: Kestrel }).__kestrel;
      await k.workerPlan(snap, "greedy", 0, seed, "closed");
      return k.workerParStatus();
    },
    { snap: snaps[0]!.snap, seed: snaps[0]!.seed },
  );
  expect(st.opts).not.toContain("omown=");
  expect(st.opts).toContain("oppm=100");
});

test("?lean=1 does not duplicate live lean=1", async ({ page }) => {
  test.setTimeout(90_000);
  await boot(page);
  const snaps = await collectSnaps(page, 1);
  await setHelpers(page, 0);
  await page.evaluate(() => {
    const u = new URL(location.href);
    u.searchParams.set("lean", "1");
    history.replaceState(null, "", u);
  });
  const st = await page.evaluate(
    async ({ snap, seed }) => {
      const k = (window as unknown as { __kestrel: Kestrel }).__kestrel;
      await k.workerPlan(snap, "greedy", 0, seed, "closed");
      return k.workerParStatus();
    },
    { snap: snaps[0]!.snap, seed: snaps[0]!.seed },
  );
  expect(st.opts).toContain("lean=1");
  expect((st.opts.match(/lean=/g) ?? []).length).toBe(1);
  expect(st.opts).toContain("omown=1");
  expect(st.opts).toContain("oppm=100");
});

test("?lean=0 plays without lean=", async ({ page }) => {
  test.setTimeout(90_000);
  await boot(page);
  const snaps = await collectSnaps(page, 1);
  await setHelpers(page, 0);
  await page.evaluate(() => {
    const u = new URL(location.href);
    u.searchParams.set("lean", "0");
    history.replaceState(null, "", u);
  });
  const st = await page.evaluate(
    async ({ snap, seed }) => {
      const k = (window as unknown as { __kestrel: Kestrel }).__kestrel;
      await k.workerPlan(snap, "greedy", 0, seed, "closed");
      return k.workerParStatus();
    },
    { snap: snaps[0]!.snap, seed: snaps[0]!.seed },
  );
  expect(st.opts).not.toContain("lean=");
  expect(st.opts).toContain("omown=1");
  expect(st.opts).toContain("oppm=100");
});

test("?oppm=0 plays without oppm= but keeps live omown=1", async ({ page }) => {
  test.setTimeout(90_000);
  await boot(page);
  const snaps = await collectSnaps(page, 1);
  await setHelpers(page, 0);
  await page.evaluate(() => {
    const u = new URL(location.href);
    u.searchParams.set("oppm", "0");
    history.replaceState(null, "", u);
  });
  const st = await page.evaluate(
    async ({ snap, seed }) => {
      const k = (window as unknown as { __kestrel: Kestrel }).__kestrel;
      await k.workerPlan(snap, "greedy", 0, seed, "closed");
      return k.workerParStatus();
    },
    { snap: snaps[0]!.snap, seed: snaps[0]!.seed },
  );
  expect(st.opts).not.toContain("oppm=");
  expect(st.opts).toContain("omown=1");
  expect(st.opts).toContain("lean=1");
  expect(st.opts).toContain("top2=6,top2w=128,top2sw=1");
});

test("?oppm=0 with live omown=1 plays like ?oppm=0&omown=0", async ({ page }) => {
  test.setTimeout(420_000);
  await boot(page);
  const mid = await collectMidgameSnap(page);
  const run = async (params: { oppm: string; omown?: string }) =>
    page.evaluate(
      async ({ snap, seed, params }) => {
        const u = new URL(location.href);
        u.searchParams.set("oppm", params.oppm);
        if (params.omown != null) u.searchParams.set("omown", params.omown);
        else u.searchParams.delete("omown");
        history.replaceState(null, "", u);
        const k = (window as unknown as { __kestrel: Kestrel }).__kestrel;
        return k.workerPlanDecision(snap, "strongest", 0, seed, "closed");
      },
      { snap: mid.snap, seed: mid.seed, params },
    );
  const a = await run({ oppm: "0" });
  const b = await run({ oppm: "0", omown: "0" });
  expect(b.plan, "plan").toEqual(a.plan);
  expect(b.mix, "mix").toEqual(a.mix);
  expect(b.pBits, "pBits").toEqual(a.pBits);
  expect(b.vBits, "vBits").toEqual(a.vBits);
});

test("hung helper during opponent prediction still completes inline", async ({ page }) => {
  test.setTimeout(180_000);
  await boot(page);
  const snaps = await collectSnaps(page, 1);
  const snap = snaps[0]!.snap;
  const hangMs = 400;
  const hung = await page.evaluate(
    async ({ snap, policy, hangMs }) => {
      const w = window as unknown as {
        __kestrel: Kestrel;
        __kestrelHelpers?: number;
        __kestrelHangOm?: boolean;
        __kestrelHangMs?: number;
      };
      w.__kestrelHelpers = 2;
      w.__kestrelHangMs = hangMs;
      w.__kestrelHangOm = true;
      const t0 = performance.now();
      const plan = await w.__kestrel.workerPlan(snap, policy, 0, 4242, "closed");
      const dt = performance.now() - t0;
      const st = await w.__kestrel.workerParStatus();
      w.__kestrelHangOm = false;
      return { dt, plan, mode: st.mode, failCount: st.failCount, opts: st.opts };
    },
    { snap, policy: OPPM_POLICY, hangMs },
  );
  expect(JSON.parse(hung.plan)).toEqual(expect.any(Array));
  expect(hung.dt).toBeGreaterThan(hangMs - 100);
  expect(hung.dt).toBeLessThan(hangMs + 60_000);
  expect(hung.failCount).toBeGreaterThanOrEqual(1);
});

test("helper failure during opponent prediction still yields a legal move", async ({ page }) => {
  test.setTimeout(180_000);
  await boot(page);
  const snaps = await collectSnaps(page, 1);
  const snap = snaps[0]!.snap;
  const out = await page.evaluate(
    async ({ snap, policy }) => {
      const w = window as unknown as {
        __kestrel: Kestrel;
        __kestrelHelpers?: number;
        __kestrelFailOm?: boolean;
        __kestrelHangMs?: number;
      };
      w.__kestrelHelpers = 2;
      w.__kestrelHangMs = 400;
      w.__kestrelFailOm = true;
      const plan = await w.__kestrel.workerPlan(snap, policy, 0, 9001, "closed");
      const st = await w.__kestrel.workerParStatus();
      w.__kestrelFailOm = false;
      return { plan, failCount: st.failCount, mode: st.mode };
    },
    { snap, policy: OPPM_POLICY },
  );
  expect(JSON.parse(out.plan)).toEqual(expect.any(Array));
  expect(out.failCount).toBeGreaterThanOrEqual(1);
});
