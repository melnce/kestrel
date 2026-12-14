import { expect, test } from "@playwright/test";
import { boot, keepAll, passIfNeeded } from "./helpers.ts";

async function godManaFig(page: import("@playwright/test").Page, player: 0 | 1): Promise<string> {
  return page.evaluate((p) => {
    const v = (window as unknown as { __kestrel: { view: (n: number) => { players: { mana: number; maxMana: number }[] } } })
      .__kestrel.view(-1);
    const pl = v.players[p]!;
    return `${pl.mana}/${pl.maxMana}`;
  }, player);
}

async function playOneUnitFromBottom(page: import("@playwright/test").Page): Promise<number> {
  const units = page.locator("#bottomHand button.card[data-kind='unit']:not([disabled])");
  const n = await units.count();
  expect(n).toBeGreaterThan(0);
  for (let i = 0; i < n; i++) {
    const card = units.nth(i);
    await card.click();
    const spots = page.locator("#board .space.highlight");
    if ((await spots.count()) === 0) continue;
    const cost = Number((await card.locator(".cost-badge").textContent()) ?? "0");
    expect(cost).toBeGreaterThan(0);
    await spots.first().click();
    const choices = page.locator("#choiceRow button");
    if (await choices.count()) await choices.first().click();
    return cost;
  }
  throw new Error("no legal unit play");
}

async function assertRoundStartSideMana(page: import("@playwright/test").Page): Promise<void> {
  await expect(page.locator("#bottomPlayerMana")).toBeVisible();
  await expect(page.locator("#topPlayerMana")).toBeVisible();
  await expect(page.locator("#bottomPlayerMana")).toHaveClass(/owner-a/);
  await expect(page.locator("#topPlayerMana")).toHaveClass(/owner-b/);
  await expect(page.locator("#bottomPlayerMana .side-letter")).toHaveText("A");
  await expect(page.locator("#topPlayerMana .side-letter")).toHaveText("B");
  const aFig = await godManaFig(page, 0);
  const bFig = await godManaFig(page, 1);
  await expect(page.locator("#bottomPlayerMana .mana-fig")).toHaveText(aFig);
  await expect(page.locator("#topPlayerMana .mana-fig")).toHaveText(bFig);
}

test("hot-seat shows both players' mana; opponent unchanged while human plans", async ({ page }) => {
  await boot(page);
  await page.locator("#modeSelect").selectOption("hotseat");
  await page.locator("#seedInput").fill("2");
  await page.locator("#startBtn").click();
  await keepAll(page);
  await keepAll(page);
  await passIfNeeded(page);
  await expect(page.locator("#readyBtn")).toBeVisible();
  await assertRoundStartSideMana(page);

  const oppBefore = await page.locator("#topPlayerMana .mana-fig").textContent();
  const selfBefore = await page.locator("#bottomPlayerMana .mana-fig").textContent();
  const startNum = Number((selfBefore ?? "").split("/")[0]);
  const maxNum = Number((selfBefore ?? "").split("/")[1]);
  const cost = await playOneUnitFromBottom(page);

  await expect(page.locator("#topPlayerMana .mana-fig")).toHaveText(oppBefore ?? "");
  await expect(page.locator("#bottomPlayerMana .mana-fig")).toHaveText(`${startNum - cost}/${maxNum}`);
});

test("vs-bot shows both players' mana; bot figure unchanged while human plans", async ({ page }) => {
  await boot(page);
  await page.locator("#modeSelect").selectOption("vs-bot");
  await page.locator("#humanSideSelect").selectOption("a");
  await page.locator("#vsBotPolicy").selectOption("greedy");
  await page.locator("#seedInput").fill("10");
  await page.locator("#startBtn").click();
  await keepAll(page);
  await expect(page.locator("#readyBtn")).toBeVisible({ timeout: 20_000 });
  await assertRoundStartSideMana(page);

  const botBefore = await page.locator("#topPlayerMana .mana-fig").textContent();
  const selfBefore = await page.locator("#bottomPlayerMana .mana-fig").textContent();
  const startNum = Number((selfBefore ?? "").split("/")[0]);
  const maxNum = Number((selfBefore ?? "").split("/")[1]);
  const cost = await playOneUnitFromBottom(page);

  await expect(page.locator("#topPlayerMana .mana-fig")).toHaveText(botBefore ?? "");
  await expect(page.locator("#bottomPlayerMana .mana-fig")).toHaveText(`${startNum - cost}/${maxNum}`);
});