import { expect, test } from "@playwright/test";
import { boot, keepAll, passIfNeeded, readyEmpty, skipReveal } from "./helpers.ts";

async function godDeckCount(page: import("@playwright/test").Page, player: 0 | 1): Promise<number> {
  return page.evaluate((p) => {
    const v = (
      window as unknown as {
        __kestrel: { view: (n: number) => { players: { deckCount: number }[] } };
      }
    ).__kestrel.view(-1);
    return v.players[p]!.deckCount;
  }, player);
}

async function assertDeckCountsForBottom(
  page: import("@playwright/test").Page,
  bottom: 0 | 1,
): Promise<void> {
  const top = (bottom === 0 ? 1 : 0) as 0 | 1;
  await expect(page.locator("#bottomDeckCount")).toBeVisible();
  await expect(page.locator("#topDeckCount")).toBeVisible();
  const bottomExpected = String(await godDeckCount(page, bottom));
  const topExpected = String(await godDeckCount(page, top));
  await expect(page.locator("#bottomDeckCount")).toHaveText(bottomExpected);
  await expect(page.locator("#topDeckCount")).toHaveText(topExpected);
}

async function startVsBot(page: import("@playwright/test").Page, seed = "10"): Promise<void> {
  await page.locator("#modeSelect").selectOption("vs-bot");
  await page.locator("#humanSideSelect").selectOption("a");
  await page.locator("#vsBotPolicy").selectOption("greedy");
  await page.locator("#seedInput").fill(seed);
  await page.locator("#startBtn").click();
  await keepAll(page);
  await passIfNeeded(page);
  await expect(page.locator("#readyBtn")).toBeVisible({ timeout: 20_000 });
}

test("vs-bot shows both deck counts matching god view after boot", async ({ page }) => {
  await boot(page);
  await startVsBot(page);
  await assertDeckCountsForBottom(page, 0);
});

test("vs-bot deck counts decrease by one after a round", async ({ page }) => {
  await boot(page);
  await startVsBot(page);
  const beforeBottom = Number(await page.locator("#bottomDeckCount").textContent());
  const beforeTop = Number(await page.locator("#topDeckCount").textContent());
  await readyEmpty(page);
  await skipReveal(page);
  await passIfNeeded(page);
  await expect(page.locator("#readyBtn")).toBeVisible({ timeout: 20_000 });
  await assertDeckCountsForBottom(page, 0);
  await expect(page.locator("#bottomDeckCount")).toHaveText(String(beforeBottom - 1));
  await expect(page.locator("#topDeckCount")).toHaveText(String(beforeTop - 1));
});

test("hot-seat deck counts match god view for both sides", async ({ page }) => {
  await boot(page);
  await page.locator("#modeSelect").selectOption("hotseat");
  await page.locator("#seedInput").fill("2");
  await page.locator("#startBtn").click();
  await keepAll(page);
  await keepAll(page);
  await passIfNeeded(page);
  await expect(page.locator("#readyBtn")).toBeVisible();
  await assertDeckCountsForBottom(page, 0);
  const beforeBottom = Number(await page.locator("#bottomDeckCount").textContent());
  const beforeTop = Number(await page.locator("#topDeckCount").textContent());
  await page.locator("#readyBtn").click();
  await passIfNeeded(page);
  await page.locator("#readyBtn").click();
  await skipReveal(page);
  await passIfNeeded(page);
  await expect(page.locator("#readyBtn")).toBeVisible();
  await assertDeckCountsForBottom(page, 0);
  await expect(page.locator("#bottomDeckCount")).toHaveText(String(beforeBottom - 1));
  await expect(page.locator("#topDeckCount")).toHaveText(String(beforeTop - 1));
});