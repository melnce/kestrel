import { expect, test } from "@playwright/test";
import { boot, keepAll, passIfNeeded, readyEmpty, skipReveal } from "./helpers.ts";

test("board unit tooltip shows printed cost from catalog", async ({ page }) => {
  await boot(page);
  await page.locator("#modeSelect").selectOption("hotseat");
  await page.locator("#seedInput").fill("2");
  await page.locator("#startBtn").click();
  await keepAll(page);
  await keepAll(page);
  await passIfNeeded(page);
  await expect(page.locator("#readyBtn")).toBeVisible();

  const units = page.locator("#bottomHand button.card[data-kind='unit']");
  const n = await units.count();
  expect(n).toBeGreaterThan(0);

  let cardId = "";
  for (let i = 0; i < n; i++) {
    await units.nth(i).click();
    const spots = page.locator("#board .space.highlight");
    if ((await spots.count()) === 0) continue;
    cardId = (await units.nth(i).getAttribute("data-card-id")) ?? "";
    await spots.first().click();
    const choices = page.locator("#choiceRow button");
    if (await choices.count()) await choices.first().click();
    break;
  }
  expect(cardId).not.toBe("");

  await page.locator("#readyBtn").click();
  await readyEmpty(page);
  await skipReveal(page);
  await passIfNeeded(page);

  const boardUnit = page.locator(`#board .space.unit[data-card-id="${cardId}"]`).first();
  await expect(boardUnit).toBeVisible({ timeout: 10_000 });

  const printedCost = await page.evaluate((id) => {
    const k = (window as unknown as { __kestrel: { catalog: { cards: { id: string; cost: number }[] } } })
      .__kestrel;
    return k.catalog.cards.find((c) => c.id === id)?.cost;
  }, cardId);
  expect(printedCost).toBeDefined();

  await boardUnit.hover();
  const tip = page.locator("#cardTip");
  await expect(tip).toBeVisible();
  await expect(tip).toContainText(`Cost ${printedCost}`);
});