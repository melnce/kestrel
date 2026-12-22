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
  workerParStatus: () => Promise<{
    isolated: boolean;
    helpers: number;
    mode: string;
    opts: string;
  }>;
  workerKillHelper: () => Promise<void>;
};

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

test("botPlan strongest is identical with 0, 2, and 6 helpers", async ({ page }) => {
  test.setTimeout(180_000);
  const logs: string[] = [];
  page.on("console", (msg) => logs.push(`${msg.type()}: ${msg.text()}`));
  await startVsBot(page, "5");
  const snap = await page.evaluate(() => {
    const g = (window as unknown as { __kestrel: { game: { snapshot: () => string } } }).__kestrel
      .game;
    return g.snapshot();
  });
  const seeds = [4242, 4259, 4276];
  const plans: Record<number, string[]> = { 0: [], 2: [], 6: [] };
  const statuses: Record<number, { helpers: number; mode: string }> = {};
  for (const h of [0, 2, 6]) {
    await page.evaluate((n) => {
      (window as unknown as { __kestrelHelpers?: number }).__kestrelHelpers = n;
    }, h);
    for (const seed of seeds) {
      const plan = await page.evaluate(
        async ({ snap, seed }) => {
          const k = (window as unknown as { __kestrel: Kestrel }).__kestrel;
          return k.workerPlan(snap, "strongest", 0, seed, "closed");
        },
        { snap, seed },
      );
      plans[h]!.push(plan);
    }
    statuses[h] = await page.evaluate(async () => {
      const k = (window as unknown as { __kestrel: Kestrel }).__kestrel;
      const st = await k.workerParStatus();
      return { helpers: st.helpers, mode: st.mode };
    });
  }
  expect(statuses[0], logs.join("\n")).toEqual({ helpers: 0, mode: "inline" });
  expect(statuses[2], logs.join("\n")).toEqual({ helpers: 2, mode: "par" });
  expect(statuses[6], logs.join("\n")).toEqual({ helpers: 6, mode: "par" });
  expect(plans[2]).toEqual(plans[0]);
  expect(plans[6]).toEqual(plans[0]);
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
