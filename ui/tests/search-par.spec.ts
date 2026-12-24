import { expect, test } from "@playwright/test";
import { ART_OK_ID, boot, keepAll, passIfNeeded } from "./helpers.ts";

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

const HANG_INJECT_MS = 400;

function artUrl(id: string): string {
  return `https://originsmeta.com/cards/art/${id}.webp`;
}

async function startVsBot(page: import("@playwright/test").Page, seed: string): Promise<void> {
  await boot(page, { mode: "vs-bot" });
  await page.locator("#vsBotPolicy").selectOption("strongest");
  await page.locator("#humanSideSelect").selectOption("a");
  await page.locator("#seedInput").fill(seed);
  await page.locator("#startBtn").click();
  await keepAll(page);
  await expect(page.locator("#readyBtn")).toBeVisible({ timeout: 90_000 });
}

test("crossOriginIsolated is true with credentialless COEP", async ({ page }) => {
  await boot(page);
  const iso = await page.evaluate(() => window.crossOriginIsolated);
  expect(iso).toBe(true);
});

type SearchDecision = {
  plan: unknown;
  mix: unknown;
  pBits: number[];
  vBits: number;
};

async function collectSnaps(
  page: import("@playwright/test").Page,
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

test("botPlan strongest mix/value is identical with 0, 2, 3, and 6 helpers", async ({ page }) => {
  test.setTimeout(420_000);
  const logs: string[] = [];
  page.on("console", (msg) => logs.push(`${msg.type()}: ${msg.text()}`));
  await boot(page);
  // Pin today's options so helper counts stay comparable now that PAR_USES_TOP2
  // is on (6 helpers would otherwise run top2).
  await page.evaluate(() => {
    const u = new URL(location.href);
    u.searchParams.set("top2", "0");
    history.replaceState(null, "", u);
  });
  const want = 20;
  const snaps = await collectSnaps(page, want);
  expect(snaps.length).toBe(want);
  const helpers = [0, 2, 3, 6];
  const byH: Record<number, SearchDecision[]> = {};
  const statuses: Record<number, { helpers: number; mode: string }> = {};
  for (const h of helpers) {
    await page.evaluate((n) => {
      (window as unknown as { __kestrelHelpers?: number }).__kestrelHelpers = n;
    }, h);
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
      return { helpers: st.helpers, mode: st.mode };
    });
  }
  expect(statuses[0], logs.join("\n")).toEqual({ helpers: 0, mode: "inline" });
  expect(statuses[2], logs.join("\n")).toEqual({ helpers: 2, mode: "par" });
  expect(statuses[3], logs.join("\n")).toEqual({ helpers: 3, mode: "par" });
  expect(statuses[6], logs.join("\n")).toEqual({ helpers: 6, mode: "par" });
  const inline = byH[0]!;
  expect(inline.length).toBe(want);
  for (const h of [2, 3, 6]) {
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

test("fallback when helpers are blocked still moves", async ({ page }) => {
  test.setTimeout(120_000);
  await startVsBot(page, "5");
  await page.evaluate(() => {
    (window as unknown as { __kestrelBlockHelpers?: boolean }).__kestrelBlockHelpers = true;
  });
  const snap = await page.evaluate(() => {
    const g = (window as unknown as { __kestrel: { game: { snapshot: () => string } } }).__kestrel
      .game;
    return g.snapshot();
  });
  const plan = await page.evaluate(async (snap) => {
    const k = (window as unknown as { __kestrel: Kestrel }).__kestrel;
    return k.workerPlan(snap, "strongest", 0, 4242, "closed");
  }, snap);
  expect(JSON.parse(plan)).toEqual(expect.any(Array));
  const st = await page.evaluate(async () => {
    const k = (window as unknown as { __kestrel: Kestrel }).__kestrel;
    return k.workerParStatus();
  });
  expect(st.mode).toBe("inline");
  expect(st.helpers).toBe(0);
  const legal = await page.evaluate(
    ({ plan }) => {
      const k = (window as unknown as { __kestrel: Kestrel }).__kestrel;
      return k.game.validate(0, plan);
    },
    { plan },
  );
  expect(legal).toBe(-1);
});

test("killing a helper mid-decision still yields a legal move", async ({ page }) => {
  test.setTimeout(120_000);
  await startVsBot(page, "8");
  await page.evaluate(() => {
    (window as unknown as { __kestrelHelpers?: number }).__kestrelHelpers = 2;
  });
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
  expect(legal).toBe(-1);
});

test("helper that fails to load worlds still matches one-core", async ({ page }) => {
  test.setTimeout(120_000);
  await startVsBot(page, "5");
  const snap = await page.evaluate(() => {
    const g = (window as unknown as { __kestrel: { game: { snapshot: () => string } } }).__kestrel
      .game;
    return g.snapshot();
  });
  const baseline = await page.evaluate(async (snap) => {
    const w = window as unknown as { __kestrel: Kestrel; __kestrelHelpers?: number };
    w.__kestrelHelpers = 0;
    return w.__kestrel.workerPlan(snap, "strongest", 0, 4242, "closed");
  }, snap);
  const t0 = Date.now();
  const plan = await page.evaluate(async (snap) => {
    const w = window as unknown as {
      __kestrel: Kestrel;
      __kestrelHelpers?: number;
      __kestrelFailWorlds?: boolean;
      __kestrelHangMs?: number;
    };
    w.__kestrelHelpers = 2;
    w.__kestrelHangMs = 400;
    w.__kestrelFailWorlds = true;
    return w.__kestrel.workerPlan(snap, "strongest", 0, 4242, "closed");
  }, snap);
  const dt = Date.now() - t0;
  expect(plan).toBe(baseline);
  expect(dt).toBeLessThan(HANG_INJECT_MS + 60_000);
  const legal = await page.evaluate(
    ({ plan }) => {
      const k = (window as unknown as { __kestrel: Kestrel }).__kestrel;
      return k.game.validate(0, plan);
    },
    { plan },
  );
  expect(legal).toBe(-1);
});

test("helper that hangs on worlds still matches one-core within the hang budget", async ({
  page,
}) => {
  test.setTimeout(120_000);
  await startVsBot(page, "5");
  const snap = await page.evaluate(() => {
    const g = (window as unknown as { __kestrel: { game: { snapshot: () => string } } }).__kestrel
      .game;
    return g.snapshot();
  });
  const baseline = await page.evaluate(async (snap) => {
    const w = window as unknown as { __kestrel: Kestrel; __kestrelHelpers?: number };
    w.__kestrelHelpers = 0;
    return w.__kestrel.workerPlan(snap, "strongest", 0, 4242, "closed");
  }, snap);
  const t0 = Date.now();
  const plan = await page.evaluate(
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
      return w.__kestrel.workerPlan(snap, "strongest", 0, 4242, "closed");
    },
    { snap, hangMs: HANG_INJECT_MS },
  );
  const dt = Date.now() - t0;
  expect(plan).toBe(baseline);
  expect(dt).toBeLessThan(HANG_INJECT_MS + 60_000);
  expect(dt).toBeGreaterThan(HANG_INJECT_MS - 200);
  const legal = await page.evaluate(
    ({ plan }) => {
      const k = (window as unknown as { __kestrel: Kestrel }).__kestrel;
      return k.game.validate(0, plan);
    },
    { plan },
  );
  expect(legal).toBe(-1);
});

test("two helper failures run 5 plans inline then try the pool again", async ({ page }) => {
  test.setTimeout(180_000);
  await startVsBot(page, "5");
  const snap = await page.evaluate(() => {
    const g = (window as unknown as { __kestrel: { game: { snapshot: () => string } } }).__kestrel
      .game;
    return g.snapshot();
  });
  const baseline = await page.evaluate(async (snap) => {
    const w = window as unknown as { __kestrel: Kestrel; __kestrelHelpers?: number };
    w.__kestrelHelpers = 0;
    return w.__kestrel.workerPlan(snap, "strongest", 0, 4242, "closed");
  }, snap);
  const plans = await page.evaluate(async (snap) => {
    const w = window as unknown as {
      __kestrel: Kestrel;
      __kestrelHelpers?: number;
      __kestrelFailWorlds?: boolean;
      __kestrelHangMs?: number;
    };
    w.__kestrelHelpers = 2;
    w.__kestrelHangMs = 400;
    w.__kestrelFailWorlds = true;
    const a = await w.__kestrel.workerPlan(snap, "strongest", 0, 4242, "closed");
    const b = await w.__kestrel.workerPlan(snap, "strongest", 0, 4242, "closed");
    w.__kestrelFailWorlds = false;
    const st = await w.__kestrel.workerParStatus();
    const modes: string[] = [];
    for (let i = 0; i < 5; i++) {
      await w.__kestrel.workerPlan(snap, "strongest", 0, 4242, "closed");
      modes.push((await w.__kestrel.workerParStatus()).mode);
    }
    const c = await w.__kestrel.workerPlan(snap, "strongest", 0, 4242, "closed");
    const st2 = await w.__kestrel.workerParStatus();
    return { a, b, c, st, st2, modes };
  }, snap);
  expect(plans.a).toBe(baseline);
  expect(plans.b).toBe(baseline);
  expect(plans.c).toBe(baseline);
  expect(plans.st.failCount).toBeGreaterThanOrEqual(2);
  expect(plans.modes.every((m) => m === "inline")).toBe(true);
  expect(plans.st2.mode).toBe("par");
  expect(plans.st2.helpers).toBe(2);
  const legal = await page.evaluate(
    ({ plan }) => {
      const k = (window as unknown as { __kestrel: Kestrel }).__kestrel;
      return k.game.validate(0, plan);
    },
    { plan: plans.c },
  );
  expect(legal).toBe(-1);
});

test("pagehide with persisted does not abandon an in-flight plan", async ({ page }) => {
  test.setTimeout(120_000);
  await startVsBot(page, "5");
  const snap = await page.evaluate(() => {
    const g = (window as unknown as { __kestrel: { game: { snapshot: () => string } } }).__kestrel
      .game;
    return g.snapshot();
  });
  const plan = await page.evaluate(async (snap) => {
    const w = window as unknown as { __kestrel: Kestrel; __kestrelHelpers?: number };
    w.__kestrelHelpers = 2;
    const pending = w.__kestrel.workerPlan(snap, "strongest", 0, 4242, "closed");
    const hide = new Event("pagehide");
    Object.defineProperty(hide, "persisted", { value: true });
    window.dispatchEvent(hide);
    return pending;
  }, snap);
  expect(JSON.parse(plan)).toEqual(expect.any(Array));
  const legal = await page.evaluate(
    ({ plan }) => {
      const k = (window as unknown as { __kestrel: Kestrel }).__kestrel;
      return k.game.validate(0, plan);
    },
    { plan },
  );
  expect(legal).toBe(-1);
});

test("pagehide without persisted rejects the pending plan so a later move can start", async ({
  page,
}) => {
  test.setTimeout(120_000);
  await startVsBot(page, "5");
  const snap = await page.evaluate(() => {
    const g = (window as unknown as { __kestrel: { game: { snapshot: () => string } } }).__kestrel
      .game;
    return g.snapshot();
  });
  const result = await page.evaluate(async (snap) => {
    const w = window as unknown as { __kestrel: Kestrel; __kestrelHelpers?: number };
    w.__kestrelHelpers = 0;
    const pending = w.__kestrel.workerPlan(snap, "strongest", 0, 4242, "closed");
    const hide = new Event("pagehide");
    Object.defineProperty(hide, "persisted", { value: false });
    window.dispatchEvent(hide);
    let rejected = false;
    try {
      await pending;
    } catch {
      rejected = true;
    }
    const plan = await w.__kestrel.workerPlan(snap, "strongest", 0, 4242, "closed");
    return { rejected, plan };
  }, snap);
  expect(result.rejected).toBe(true);
  expect(JSON.parse(result.plan)).toEqual(expect.any(Array));
});

test("card art still loads under credentialless COEP", async ({ page }) => {
  const artReqs: string[] = [];
  page.on("request", (req) => {
    if (req.url().includes("originsmeta.com/cards/art/")) artReqs.push(req.url());
  });
  await boot(page);
  await page.locator("#modeSelect").selectOption("hotseat");
  await page.locator("#seedInput").fill("2");
  await page.locator("#startBtn").click();
  await keepAll(page);
  await keepAll(page);
  await passIfNeeded(page);
  await expect(page.locator("#readyBtn")).toBeVisible();
  const expected = artUrl(ART_OK_ID);
  const withArt = page.locator(`#bottomHand button.card[data-card-id="${ART_OK_ID}"]`);
  await expect(withArt.first()).toBeVisible();
  await expect(withArt.first().locator("img.card-art")).toHaveAttribute("src", expected);
  expect(artReqs.some((u) => u.includes(ART_OK_ID))).toBeTruthy();
});
