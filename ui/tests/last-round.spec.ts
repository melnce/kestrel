import { expect, type Page, test } from "@playwright/test";
import {
  boot,
  keepAll,
  passIfNeeded,
  playFirstLegalUnit,
  readyEmpty,
  skipReveal,
} from "./helpers.ts";

async function autoReveal(page: Page): Promise<void> {
  const auto = page.locator("#revealAuto");
  await expect(auto).toBeEnabled({ timeout: 15_000 });
  await auto.click();
  await expect(page.locator("#readyBtn")).toBeVisible({ timeout: 60_000 });
}

async function vsBotThroughOneRound(page: Page, seed: string): Promise<void> {
  await page.locator("#modeSelect").selectOption("vs-bot");
  await page.locator("#humanSideSelect").selectOption("a");
  await page.locator("#vsBotPolicy").selectOption("eager");
  await page.locator("#deckASelect").selectOption("three-pigs.json");
  await page.locator("#deckBSelect").selectOption("king-arthur.json");
  await page.locator("#seedInput").fill(seed);
  await page.locator("#startBtn").click();
  await keepAll(page);
  await passIfNeeded(page);
  await expect(page.locator("#readyBtn")).toBeVisible({ timeout: 15_000 });
  await readyEmpty(page);
  await autoReveal(page);
}

test("vs-bot: Back from planning opens history before round-begins", async ({ page }) => {
  test.setTimeout(120_000);
  await boot(page);
  await vsBotThroughOneRound(page, "5");
  await expect(page.locator("#roundNumber")).toHaveText("2");
  const handCount = await page.locator("#bottomHand button.card").count();
  const lastRound = page.locator("#revealPrev");
  await expect(lastRound).toBeEnabled();
  await lastRound.click();
  await expect(page.locator("#historyRoundRow")).toBeVisible();
  const labels = await page.locator("#stepList button").allTextContents();
  expect(labels.some((t) => /round \d+ begins/.test(t))).toBeTruthy();
  const counter = await page.locator("#stepCounter").textContent();
  expect(counter).toMatch(/^(\d+) \/ (\d+)$/);
  const m = counter!.match(/^(\d+) \/ (\d+)$/);
  const n = Number(m![2]);
  // Back from planning lands on the step before "round N begins".
  expect(m![1]).toBe(String(n - 1));
  await expect(page.locator("#historyRoundSelect")).toHaveValue("0");
  await expect(page.locator("#historyRoundSelect option:checked")).toHaveText(/Round 1/);
  await page.locator("#revealPrev").click();
  const counter2 = await page.locator("#stepCounter").textContent();
  expect(counter2).toBe(`${n - 2} / ${n}`);
  await page.locator("#historyBackBtn").click();
  await expect(page.locator("#readyBtn")).toBeVisible();
  await expect(page.locator("#roundNumber")).toHaveText("2");
  expect(await page.locator("#bottomHand button.card").count()).toBe(handCount);
  await page.locator("#readyBtn").click();
  await expect(page.locator("#botThinking")).toBeHidden({ timeout: 60_000 });
  await expect(page.locator("#revealSkip")).toBeEnabled({ timeout: 15_000 });
});

test("vs-bot: ArrowLeft during planning opens last round before round-begins", async ({ page }) => {
  test.setTimeout(120_000);
  await boot(page);
  await vsBotThroughOneRound(page, "43");
  await expect(page.locator("#revealPrev")).toBeEnabled();
  await page.keyboard.press("ArrowLeft");
  await expect(page.locator("#historyRoundRow")).toBeVisible();
  const counter = await page.locator("#stepCounter").textContent();
  expect(counter).toMatch(/^(\d+) \/ (\d+)$/);
  const m = counter!.match(/^(\d+) \/ (\d+)$/);
  const n = Number(m![2]);
  expect(m![1]).toBe(String(n - 1));
  await page.locator("#historyBackBtn").click();
  await expect(page.locator("#readyBtn")).toBeVisible();
});

test("Back from planning is disabled before any round resolves", async ({ page }) => {
  await boot(page);
  await page.locator("#modeSelect").selectOption("vs-bot");
  await page.locator("#vsBotPolicy").selectOption("random");
  await page.locator("#seedInput").fill("1");
  await page.locator("#startBtn").click();
  await keepAll(page);
  await passIfNeeded(page);
  await expect(page.locator("#readyBtn")).toBeVisible({ timeout: 15_000 });
  await expect(page.locator("#revealPrev")).toBeDisabled();
});

test("planning queue survives last-round history and back", async ({ page }) => {
  test.setTimeout(120_000);
  await boot(page);
  await vsBotThroughOneRound(page, "5");
  await playFirstLegalUnit(page);
  const pending = (await page.locator("#planList").textContent()) ?? "";
  expect(pending).not.toMatch(/Plan is empty/);
  await page.locator("#revealPrev").click();
  await expect(page.locator("#historyRoundRow")).toBeVisible();
  await page.locator("#historyBackBtn").click();
  await expect(page.locator("#planList")).toHaveText(pending);
});

test("hot-seat: Back from planning enabled after empty round", async ({ page }) => {
  await boot(page);
  await page.locator("#modeSelect").selectOption("hotseat");
  await page.locator("#seedInput").fill("2");
  await page.locator("#startBtn").click();
  await keepAll(page);
  await keepAll(page);
  await passIfNeeded(page);
  await expect(page.locator("#readyBtn")).toBeVisible();
  await expect(page.locator("#revealPrev")).toBeDisabled();
  await page.locator("#readyBtn").click();
  await passIfNeeded(page);
  await page.locator("#readyBtn").click();
  await skipReveal(page);
  await passIfNeeded(page);
  await expect(page.locator("#readyBtn")).toBeVisible();
  await expect(page.locator("#revealPrev")).toBeEnabled();
});