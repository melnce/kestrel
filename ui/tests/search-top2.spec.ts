import { expect, test } from "@playwright/test";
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

async function enableTop2(page: import("@playwright/test").Page): Promise<void> {
  await page.evaluate(() => {
    const w = window as unknown as { __kestrelTop2?: boolean };
    w.__kestrelTop2 = true;
    const u = new URL(location.href);
    u.searchParams.set("top2", "1");
    history.replaceState(null, "", u);
  });
}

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

async function startVsBot(page: import("@playwright/test").Page, seed: string): Promise<void> {
  await boot(page, { mode: "vs-bot" });
  await enableTop2(page);
  await page.locator("#vsBotPolicy").selectOption("strongest");
  await page.locator("#humanSideSelect").selectOption("a");
  await page.locator("#seedInput").fill(seed);
  await page.locator("#startBtn").click();
  await keepAll(page);
  await expect(page.locator("#readyBtn")).toBeVisible({ timeout: 90_000 });
}

test("?top2=1 mix/value is identical with 0, 2, and 4 helpers (open and closed)", async ({
  page,
}) => {
  test.setTimeout(900_000);
  const logs: string[] = [];
  page.on("console", (msg) => logs.push(`${msg.type()}: ${msg.text()}`));
  await boot(page);
  await enableTop2(page);
  const want = 12;
  const snaps = await collectSnaps(page, want);
  expect(snaps.length).toBe(want);
  const helpers = [0, 2, 4];
  for (const deckInfo of ["closed", "open"] as const) {
    const byH: Record<number, SearchDecision[]> = {};
    const statuses: Record<number, { helpers: number; mode: string; opts: string }> = {};
    for (const h of helpers) {
      await page.evaluate((n) => {
        (window as unknown as { __kestrelHelpers?: number }).__kestrelHelpers = n;
      }, h);
      const decs: SearchDecision[] = [];
      for (const s of snaps) {
        const d = await page.evaluate(
          async ({ snap, seed, deckInfo }) => {
            const k = (window as unknown as { __kestrel: Kestrel }).__kestrel;
            return k.workerPlanDecision(snap, "strongest", 0, seed, deckInfo);
          },
          { snap: s.snap, seed: s.seed, deckInfo },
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
      expect(statuses[h]!.opts, `helpers=${h} ${deckInfo}`).toContain("top2=5");
    }
    const inline = byH[0]!;
    expect(inline.length).toBe(want);
    for (const h of [2, 4]) {
      const got = byH[h]!;
      expect(got.length, `helpers=${h} ${deckInfo}`).toBe(want);
      for (let i = 0; i < want; i++) {
        expect(got[i]!.plan, `${deckInfo} helpers=${h} decision ${i} plan`).toEqual(inline[i]!.plan);
        expect(got[i]!.mix, `${deckInfo} helpers=${h} decision ${i} mix`).toEqual(inline[i]!.mix);
        expect(got[i]!.pBits, `${deckInfo} helpers=${h} decision ${i} pBits`).toEqual(
          inline[i]!.pBits,
        );
        expect(got[i]!.vBits, `${deckInfo} helpers=${h} decision ${i} vBits`).toEqual(
          inline[i]!.vBits,
        );
      }
    }
  }
});

test("?top2=1 killing a helper mid-decision still yields a legal move", async ({ page }) => {
  test.setTimeout(180_000);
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
  expect(JSON.parse(plan)).toEqual(expect.any(Array));
  expect(legal).toBe(-1);
});
