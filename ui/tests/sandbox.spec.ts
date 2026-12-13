import { expect, test } from "@playwright/test";
import { boot, emptyRoundHotseat, godView, keepAll, namesOf, passIfNeeded, readyEmpty, skipReveal } from "./helpers.ts";

test("hot-seat empty plans reach round 3 without leaking B's hand", async ({ page }) => {
  await boot(page);
  await page.locator("#modeSelect").selectOption("hotseat");
  await page.locator("#seedInput").fill("1");
  await page.locator("#startBtn").click();
  await keepAll(page);
  await keepAll(page);
  await emptyRoundHotseat(page);
  await emptyRoundHotseat(page);
  await passIfNeeded(page);
  await expect(page.locator("#roundNumber")).toHaveText("3");
  await expect(page.locator("#readyBtn")).toBeVisible();
  const god = await godView(page);
  const aNames = new Set(namesOf(god.players[0]!.hand));
  const bNames = namesOf(god.players[1]!.hand);
  for (const name of bNames) {
    if (aNames.has(name)) continue;
    await expect(page.locator(`text=${name}`)).toHaveCount(0);
    await expect(page.locator(`[data-card-name="${name}"]`)).toHaveCount(0);
  }
});

test("hot-seat A plays a highlighted unit onto the board", async ({ page }) => {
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
  let placed = "";
  for (let i = 0; i < n; i++) {
    await units.nth(i).click();
    const spots = page.locator("#board .space.highlight");
    if ((await spots.count()) === 0) continue;
    placed = (await units.nth(i).getAttribute("data-card-name")) ?? "";
    await spots.first().click();
    const choices = page.locator("#choiceRow button");
    if (await choices.count()) await choices.first().click();
    break;
  }
  expect(placed).not.toBe("");
  await page.locator("#readyBtn").click();
  await readyEmpty(page);
  await skipReveal(page);
  await passIfNeeded(page);
  await expect(page.locator(`#board [data-unit-name="${placed}"]`)).toHaveCount(1);
});

test("watch eager vs random reaches outcome at max speed", async ({ page }) => {
  test.setTimeout(60_000);
  await boot(page);
  await page.locator("#modeSelect").selectOption("watch");
  await page.locator("#policyASelect").selectOption("eager");
  await page.locator("#policyBSelect").selectOption("random");
  await page.locator("#watchSpeed").evaluate((el) => {
    const input = el as HTMLInputElement;
    input.value = "10";
  });
  await page.locator("#seedInput").fill("3");
  await page.locator("#startBtn").click();
  await expect(page.locator("#outcomeScreen")).toBeVisible({ timeout: 60_000 });
});

test("save game, reload, scrub to round 2, play from here", async ({ page }) => {
  await boot(page);
  await page.locator("#modeSelect").selectOption("hotseat");
  await page.locator("#seedInput").fill("4");
  await page.locator("#startBtn").click();
  await keepAll(page);
  await keepAll(page);
  await emptyRoundHotseat(page);
  await emptyRoundHotseat(page);
  await passIfNeeded(page);
  await expect(page.locator("#roundNumber")).toHaveText("3");
  const [download] = await Promise.all([page.waitForEvent("download"), page.locator("#saveGameBtn").click()]);
  const file = await download.path();
  expect(file).toBeTruthy();
  await page.reload();
  await expect(page.locator("#startScreen")).toBeVisible({ timeout: 30_000 });
  await page.locator("#loadInput").setInputFiles(file!);
  await expect(page.locator("#replayScreen")).toBeVisible();
  await page.locator("#roundScrubber").evaluate((el) => {
    const input = el as HTMLInputElement;
    input.value = "2";
    input.dispatchEvent(new Event("input", { bubbles: true }));
  });
  await expect(page.locator("#scrubRound")).toHaveText("2");
  await page.locator("#playFromHereBtn").click();
  await expect(page.locator("#roundNumber")).toHaveText("2");
  await passIfNeeded(page);
  await expect(page.locator("#roundNumber")).toHaveText("2");
  await expect(page.locator("#readyBtn")).toBeVisible();
});

test("play vs bot: three empty human plans, bot hand stays hidden", async ({ page }) => {
  await boot(page);
  await page.locator("#modeSelect").selectOption("vs-bot");
  await page.locator("#humanSideSelect").selectOption("a");
  await page.locator("#vsBotPolicy").selectOption("eager");
  await expect(page.locator("#showBotHandToggle")).not.toBeChecked();
  await page.locator("#seedInput").fill("5");
  await page.locator("#startBtn").click();
  await keepAll(page);
  for (let i = 0; i < 3; i++) {
    await expect(page.locator("#readyBtn")).toBeVisible({ timeout: 10_000 });
    await page.locator("#readyBtn").click();
    await skipReveal(page);
  }
  await expect(page.locator("#topHand [data-card-name]")).toHaveCount(0);
  await expect(page.locator("#topHand .card.back").first()).toBeVisible();
});

test("play vs bot: bot hand stays hidden during reveal", async ({ page }) => {
  await boot(page);
  await page.locator("#modeSelect").selectOption("vs-bot");
  await page.locator("#humanSideSelect").selectOption("a");
  await page.locator("#vsBotPolicy").selectOption("eager");
  await expect(page.locator("#showBotHandToggle")).not.toBeChecked();
  await page.locator("#seedInput").fill("5");
  await page.locator("#startBtn").click();
  await keepAll(page);
  await expect(page.locator("#readyBtn")).toBeVisible({ timeout: 10_000 });
  await page.locator("#readyBtn").click();
  await expect(page.locator("#revealBar")).toBeVisible({ timeout: 10_000 });
  await expect(page.locator("#topHand [data-card-name]")).toHaveCount(0);
});

test("hot-seat: both hands face-down during reveal", async ({ page }) => {
  await boot(page);
  await page.locator("#modeSelect").selectOption("hotseat");
  await page.locator("#seedInput").fill("1");
  await page.locator("#startBtn").click();
  await keepAll(page);
  await keepAll(page);
  await readyEmpty(page);
  await readyEmpty(page);
  await expect(page.locator("#revealBar")).toBeVisible({ timeout: 10_000 });
  await expect(page.locator("#bottomHand [data-card-name]")).toHaveCount(0);
});
