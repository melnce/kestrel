import { expect, test, type Page } from "@playwright/test";
import { boot, keepAll, passIfNeeded, playFirstLegalUnit, readyEmpty } from "./helpers.ts";

type HandCard = { uid: number | null; name: string };

async function playerHand(page: Page, player: number): Promise<{ uids: number[]; names: string[] }> {
  return page.evaluate((p) => {
    const k = (
      window as unknown as { __kestrel: { view: (v: number) => { players: { hand: HandCard[] | { count: number } }[] } } }
    ).__kestrel;
    const hand = k.view(-1).players[p]!.hand;
    if (!Array.isArray(hand)) throw new Error(`player ${p} hand is hidden`);
    return {
      uids: hand.map((c) => c.uid).filter((u): u is number => u != null),
      names: hand.map((c) => c.name),
    };
  }, player);
}

async function expectCanPlanAgain(page: Page, round: string, hand: { uids: number[]; names: string[] }): Promise<void> {
  await passIfNeeded(page);
  await expect(page.locator("#revealBar")).toBeHidden();
  await expect(page.locator("#droppedNote")).toBeHidden();
  await expect(page.locator("#readyBtn")).toBeVisible({ timeout: 10_000 });
  await expect(page.locator("#roundNumber")).toHaveText(round);
  const restored = await playerHand(page, 0);
  expect(restored.uids).toEqual(hand.uids);
  expect(restored.names).toEqual(hand.names);
  await expect(page.locator("#bottomHand button.card[data-kind='unit']:not([disabled])")).not.toHaveCount(0);
  await expect(page.locator("#planList")).toContainText("Plan is empty");
  const placed = await playFirstLegalUnit(page);
  expect(placed.name).not.toBe("");
  await expect(page.locator("#planList .plan-item")).toHaveCount(1);
  await expect(page.locator("#planList")).toContainText(placed.name);
}

async function startHotseatToReveal(page: Page): Promise<{ round: string; hand: { uids: number[]; names: string[] } }> {
  await boot(page);
  await page.locator("#modeSelect").selectOption("hotseat");
  await page.locator("#seedInput").fill("2");
  await page.locator("#startBtn").click();
  await keepAll(page);
  await keepAll(page);
  await passIfNeeded(page);
  await expect(page.locator("#readyBtn")).toBeVisible();
  const round = ((await page.locator("#roundNumber").textContent()) ?? "").trim();
  const hand = await playerHand(page, 0);
  await playFirstLegalUnit(page);
  await page.locator("#readyBtn").click();
  await readyEmpty(page);
  await expect(page.locator("#revealBar")).toBeVisible({ timeout: 10_000 });
  await expect(page.locator("#undoRoundBtn")).toBeVisible();
  return { round, hand };
}

test("hot-seat: Undo round during reveal lets you plan again", async ({ page }) => {
  const { round, hand } = await startHotseatToReveal(page);
  await page.locator("#undoRoundBtn").click();
  await expectCanPlanAgain(page, round, hand);
});

test("hot-seat: Undo round while Auto is running lets you plan again", async ({ page }) => {
  const { round, hand } = await startHotseatToReveal(page);
  await expect(page.locator("#revealAuto")).toBeVisible();
  await page.locator("#revealAuto").click();
  await page.locator("#undoRoundBtn").click();
  await expectCanPlanAgain(page, round, hand);
  await expect(page.locator("#passCover")).toBeHidden();
  await expect(page.locator("#revealBar")).toBeHidden();
});

test("vs-bot: Undo round during reveal lets you plan again", async ({ page }) => {
  test.setTimeout(60_000);
  await boot(page);
  await page.locator("#modeSelect").selectOption("vs-bot");
  await page.locator("#humanSideSelect").selectOption("a");
  await page.locator("#vsBotPolicy").selectOption("eager");
  await page.locator("#seedInput").fill("5");
  await page.locator("#startBtn").click();
  await keepAll(page);
  await expect(page.locator("#readyBtn")).toBeVisible({ timeout: 15_000 });
  const round = ((await page.locator("#roundNumber").textContent()) ?? "").trim();
  const hand = await playerHand(page, 0);
  await playFirstLegalUnit(page);
  await expect(page.locator("#botThinking")).toBeHidden({ timeout: 60_000 });
  await page.locator("#readyBtn").click();
  await expect(page.locator("#revealBar")).toBeVisible({ timeout: 10_000 });
  await expect(page.locator("#undoRoundBtn")).toBeVisible();
  await page.locator("#undoRoundBtn").click();
  await expectCanPlanAgain(page, round, hand);
});
