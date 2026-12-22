import { expect, test } from "@playwright/test";
import { boot, keepAll, playFirstLegalUnit } from "./helpers.ts";
import { withRevealStart, type GameView, type Plan, type ResolveResult } from "../src/history.ts";

type Play = { play: string; hand?: number; l?: number; s?: number };

async function trimBotToOneUnit(page: import("@playwright/test").Page): Promise<void> {
  await page.evaluate(() => {
    const k = (
      window as unknown as { __kestrel: { plans: () => Play[][]; setPlan: (p: 0 | 1, plan: Play[]) => void } }
    ).__kestrel;
    const unit = k.plans()[1]!.find((p) => p.play === "unit");
    if (!unit) throw new Error("bot has no unit play");
    k.setPlan(1, [unit]);
  });
}

test("withRevealStart drops accepted plans from array and count hands", () => {
  const start = {
    players: [
      { hand: [{ uid: 1, name: "Mary" }, { uid: 2, name: "Musketeer" }] },
      { hand: { count: 6 } },
    ],
  } as unknown as GameView;
  const plans: [Plan, Plan] = [
    [{ play: "unit", hand: 1, l: 0, s: 0, targets: [], choices: [] }],
    [
      { play: "unit", hand: 99, l: 0, s: 1, targets: [], choices: [] },
      { play: "move", unit: 7, l: 1, s: 0 },
    ],
  ];
  const result: ResolveResult = { accepted: [1, 2], steps: [] };
  const out = withRevealStart(start, plans, result);
  const a = out.steps[0]!.view.players[0]!.hand;
  const b = out.steps[0]!.view.players[1]!.hand;
  expect(Array.isArray(a) ? a.map((c) => c.uid) : a).toEqual([2]);
  expect(b).toEqual({ count: 5 });
});

test("vs-bot: reveal-start hand count already excludes planned cards", async ({ page }) => {
  await boot(page);
  await page.locator("#modeSelect").selectOption("vs-bot");
  await page.locator("#humanSideSelect").selectOption("a");
  await page.locator("#vsBotPolicy").selectOption("eager");
  await expect(page.locator("#showBotHandToggle")).not.toBeChecked();
  await page.locator("#seedInput").fill("5");
  await page.locator("#startBtn").click();
  await keepAll(page);
  await expect(page.locator("#readyBtn")).toBeVisible({ timeout: 15_000 });
  await playFirstLegalUnit(page);
  await expect(page.locator("#botThinking")).toBeHidden({ timeout: 60_000 });
  await expect
    .poll(async () =>
      page.evaluate(() => {
        const k = (window as unknown as { __kestrel: { plans: () => { play: string }[][] } }).__kestrel;
        return k.plans()[1]?.some((p) => p.play === "unit") ?? false;
      }),
    )
    .toBeTruthy();
  await trimBotToOneUnit(page);

  const planned = await page.evaluate(() => {
    type Hand = { uid: number; name: string }[] | { count: number };
    const k = (
      window as unknown as {
        __kestrel: {
          view: (v: number) => { players: { hand: Hand }[] };
          plans: () => Play[][];
        };
      }
    ).__kestrel;
    const hidden = k.view(0).players[1]!.hand;
    const count = Array.isArray(hidden) ? hidden.length : hidden.count;
    const nPlan = k.plans()[1]!.filter((p) => p.play === "unit" || p.play === "spell").length;
    return { count, nPlan };
  });
  expect(planned.nPlan).toBe(1);

  await page.locator("#readyBtn").click();
  await expect(page.locator("#revealBar")).toBeVisible({ timeout: 10_000 });
  await expect(page.locator("#stepLabel")).toContainText("placed face-down");
  await expect(page.locator("#topHand .card.back")).toHaveCount(planned.count - planned.nPlan);

  await page.locator("#revealNext").click();
  await expect(page.locator("#stepLabel")).toContainText(/plays /);
  await expect(page.locator("#topHand .card.back")).toHaveCount(planned.count - planned.nPlan);
});
