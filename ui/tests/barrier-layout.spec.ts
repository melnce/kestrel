import { expect, test } from "@playwright/test";
import { boot, keepAll } from "./helpers.ts";

test.describe("barrier stack order", () => {
  test.use({ viewport: { width: 1366, height: 768 } });

  test("each lane stacks top barrier, top units, location, bottom units, bottom barrier", async ({
    page,
  }) => {
    await boot(page);
    await page.locator("#modeSelect").selectOption("vs-bot");
    await page.locator("#humanSideSelect").selectOption("a");
    await page.locator("#vsBotPolicy").selectOption("greedy");
    await page.locator("#seedInput").fill("10");
    await page.locator("#startBtn").click();
    await keepAll(page);
    await expect(page.locator("#board")).toBeVisible();
    await expect(page.locator("#readyBtn")).toBeVisible({ timeout: 20_000 });

    const layout = await page.evaluate(() => {
      const bottom = 0;
      const top = 1;
      const tol = 2;
      const lanes = [...document.querySelectorAll("#board .lane")];
      const issues: string[] = [];
      for (let i = 0; i < lanes.length; i++) {
        const lane = lanes[i]!;
        const laneBox = lane.getBoundingClientRect();
        const topBar = lane.querySelector(`[data-act="barrier"][data-p="${top}"]`);
        const botBar = lane.querySelector(`[data-act="barrier"][data-p="${bottom}"]`);
        const loc = lane.querySelector(".loc-card");
        const topSpaces = [...lane.querySelectorAll(`[data-act="space"][data-p="${top}"]`)];
        const botSpaces = [...lane.querySelectorAll(`[data-act="space"][data-p="${bottom}"]`)];
        if (!topBar || !botBar || !loc || !topSpaces.length || !botSpaces.length) {
          issues.push(`lane ${i}: missing elements`);
          continue;
        }
        const tb = topBar.getBoundingClientRect();
        const bb = botBar.getBoundingClientRect();
        const lc = loc.getBoundingClientRect();
        const tsMin = Math.min(...topSpaces.map((e) => e.getBoundingClientRect().top));
        const tsMax = Math.max(...topSpaces.map((e) => e.getBoundingClientRect().bottom));
        const bsMin = Math.min(...botSpaces.map((e) => e.getBoundingClientRect().top));
        const bsMax = Math.max(...botSpaces.map((e) => e.getBoundingClientRect().bottom));
        if (tb.bottom > tsMin + tol) issues.push(`lane ${i}: top barrier not above top spaces`);
        if (tsMax > lc.top + tol) issues.push(`lane ${i}: top spaces not above location`);
        if (lc.bottom > bsMin + tol) issues.push(`lane ${i}: location not above bottom spaces`);
        if (bsMax > bb.top + tol) issues.push(`lane ${i}: bottom spaces not above bottom barrier`);
        if (tb.width < laneBox.width * 0.95) issues.push(`lane ${i}: top barrier too narrow`);
        if (bb.width < laneBox.width * 0.95) issues.push(`lane ${i}: bottom barrier too narrow`);
      }
      const se = document.scrollingElement!;
      return {
        issues,
        scrollHeight: se.scrollHeight,
        innerHeight: window.innerHeight,
      };
    });
    expect(layout.issues, layout.issues.join("; ")).toEqual([]);
    expect(layout.scrollHeight).toBeLessThanOrEqual(layout.innerHeight + 1);
  });

  test("vs-bot with B at bottom keeps barrier order", async ({ page }) => {
    await boot(page);
    await page.locator("#modeSelect").selectOption("vs-bot");
    await page.locator("#humanSideSelect").selectOption("b");
    await page.locator("#vsBotPolicy").selectOption("greedy");
    await page.locator("#seedInput").fill("10");
    await page.locator("#startBtn").click();
    await keepAll(page);
    await expect(page.locator("#readyBtn")).toBeVisible({ timeout: 20_000 });

    const issues = await page.evaluate(() => {
      const bottom = 1;
      const top = 0;
      const tol = 2;
      const out: string[] = [];
      for (const [i, lane] of [...document.querySelectorAll("#board .lane")].entries()) {
        const topBar = lane.querySelector(`[data-act="barrier"][data-p="${top}"]`);
        const botBar = lane.querySelector(`[data-act="barrier"][data-p="${bottom}"]`);
        const loc = lane.querySelector(".loc-card");
        const topSpaces = [...lane.querySelectorAll(`[data-act="space"][data-p="${top}"]`)];
        const botSpaces = [...lane.querySelectorAll(`[data-act="space"][data-p="${bottom}"]`)];
        if (!topBar || !botBar || !loc) continue;
        const tb = topBar.getBoundingClientRect();
        const tsMin = Math.min(...topSpaces.map((e) => e.getBoundingClientRect().top));
        const lc = loc.getBoundingClientRect();
        const bsMax = Math.max(...botSpaces.map((e) => e.getBoundingClientRect().bottom));
        const bb = botBar.getBoundingClientRect();
        if (tb.bottom > tsMin + tol) out.push(`lane ${i}: top barrier order`);
        if (bsMax > bb.top + tol) out.push(`lane ${i}: bottom barrier order`);
      }
      return out;
    });
    expect(issues).toEqual([]);
  });
});