import { expect, test, type Page } from "@playwright/test";
import { parseCombatLunge } from "../src/anim.ts";
import {
  boot,
  keepAll,
  passIfNeeded,
  playFirstLegalUnit,
  readyEmpty,
} from "./helpers.ts";

function boxClose(
  a: { x: number; y: number; width: number; height: number },
  b: { x: number; y: number; width: number; height: number },
): void {
  expect(Math.abs(a.x - b.x)).toBeLessThanOrEqual(1);
  expect(Math.abs(a.y - b.y)).toBeLessThanOrEqual(1);
  expect(Math.abs(a.width - b.width)).toBeLessThanOrEqual(1);
  expect(Math.abs(a.height - b.height)).toBeLessThanOrEqual(1);
}

async function boardSnapshot(page: Page) {
  return page.evaluate(() => {
    const units = [...document.querySelectorAll("#board .space.unit")].map((el) => {
      const n = el as HTMLElement;
      return {
        p: n.dataset.p,
        l: n.dataset.l,
        s: n.dataset.s,
        uid: n.dataset.uid,
        name: n.dataset.unitName,
      };
    });
    const backs = [...document.querySelectorAll("#board .space.card.back")].map((el) => {
      const n = el as HTMLElement;
      return { p: n.dataset.p, l: n.dataset.l, s: n.dataset.s };
    });
    const barriers = [...document.querySelectorAll("#board .barrier")].map((el) => {
      const n = el as HTMLElement;
      return {
        p: n.dataset.p,
        l: n.dataset.l,
        hp: n.querySelector(".hp-readout")?.textContent ?? "",
      };
    });
    const uids = units.map((u) => u.uid).filter(Boolean) as string[];
    return {
      units,
      backs,
      barriers,
      fx: document.querySelectorAll(".anim-fx").length,
      uniqueUids: new Set(uids).size === uids.length,
    };
  });
}

async function startRevealWithUnit(page: Page): Promise<void> {
  await boot(page);
  await page.locator("#modeSelect").selectOption("hotseat");
  await page.locator("#seedInput").fill("2");
  await page.locator("#startBtn").click();
  await keepAll(page);
  await keepAll(page);
  await passIfNeeded(page);
  await expect(page.locator("#readyBtn")).toBeVisible();
  await expect(page.locator("#animToggleLive")).toBeChecked();
  await playFirstLegalUnit(page);
  await page.locator("#readyBtn").click();
  await readyEmpty(page);
  await expect(page.locator("#revealBar")).toBeVisible({ timeout: 10_000 });
  await expect(page.locator("#revealNext")).toBeVisible();
}

test("parseCombatLunge reads attacker, across-unit, and barrier targets", () => {
  expect(parseCombatLunge("combat L2 S2: Little Pig (B) hits A's barrier for 1")).toEqual({
    l: 2,
    s: 2,
    attackers: [1],
    target: { kind: "barrier", p: 0, l: 2 },
  });
  expect(
    parseCombatLunge("combat L0 S0: Piglet (A) hits Big Bad Wolf (B) for 2; Big Bad Wolf (B) destroys Piglet (A)"),
  ).toEqual({
    l: 0,
    s: 0,
    attackers: [0, 1],
    target: { kind: "unit", p: 1 },
  });
  expect(parseCombatLunge("combat L0 S1: Musketeer (A) hits B's L2 barrier for 2")).toEqual({
    l: 0,
    s: 1,
    attackers: [0],
    target: { kind: "barrier", p: 1, l: 2 },
  });
  expect(parseCombatLunge("combat L1 S0: Vanilla (A), Wolf (B) attack")).toEqual({
    l: 1,
    s: 0,
    attackers: [0, 1],
    target: null,
  });
  expect(parseCombatLunge("combat L0 S0")).toBeNull();
  expect(parseCombatLunge("combat")).toBeNull();
  expect(parseCombatLunge("A plays Vanilla at L0 S0")).toBeNull();
});

test("animations default on; rapid Next matches the final step with no leftover fx", async ({ page }) => {
  await startRevealWithUnit(page);
  const n = await page.locator("#stepList button").count();
  expect(n).toBeGreaterThan(2);
  for (let i = 1; i < n; i++) {
    await page.locator("#revealNext").click();
  }
  await expect(page.locator("#stepCounter")).toHaveText(`${n} / ${n}`);
  await expect.poll(async () => (await boardSnapshot(page)).fx).toBe(0);
  const afterRapid = await boardSnapshot(page);
  expect(afterRapid.uniqueUids).toBeTruthy();
  await page.locator("#stepList button").last().click();
  await expect.poll(async () => (await boardSnapshot(page)).fx).toBe(0);
  expect(await boardSnapshot(page)).toEqual(afterRapid);
});

test("Prev/Next bounding boxes stay put before, during, and after a flip", async ({ page }) => {
  await startRevealWithUnit(page);
  await expect(page.locator("#revealNext")).toBeVisible();
  const next0 = await page.locator("#revealNext").boundingBox();
  const prev0 = await page.locator("#revealPrev").boundingBox();
  expect(next0).toBeTruthy();
  expect(prev0).toBeTruthy();

  await page.locator("#revealNext").click();
  const nextDuring = await page.locator("#revealNext").boundingBox();
  const prevDuring = await page.locator("#revealPrev").boundingBox();
  expect(nextDuring).toBeTruthy();
  expect(prevDuring).toBeTruthy();
  boxClose(nextDuring!, next0!);
  boxClose(prevDuring!, prev0!);

  await page.waitForTimeout(400);
  const nextAfter = await page.locator("#revealNext").boundingBox();
  const prevAfter = await page.locator("#revealPrev").boundingBox();
  expect(nextAfter).toBeTruthy();
  expect(prevAfter).toBeTruthy();
  boxClose(nextAfter!, next0!);
  boxClose(prevAfter!, prev0!);
});

test("prefers-reduced-motion: reduce starts no animations after a step", async ({ page }) => {
  await page.emulateMedia({ reducedMotion: "reduce" });
  await startRevealWithUnit(page);
  await page.locator("#revealNext").click();
  await expect(page.locator("#stepCounter")).toContainText("/");
  await expect
    .poll(async () => page.evaluate(() => document.getAnimations().length))
    .toBe(0);
  await expect(page.locator(".anim-fx")).toHaveCount(0);
});

test("planning still fits 1920x1080 without page scroll", async ({ page }) => {
  await page.setViewportSize({ width: 1920, height: 1080 });
  await boot(page);
  await page.locator("#modeSelect").selectOption("hotseat");
  await page.locator("#seedInput").fill("2");
  await page.locator("#startBtn").click();
  await keepAll(page);
  await keepAll(page);
  await passIfNeeded(page);
  await expect(page.locator("#readyBtn")).toBeVisible();
  const metrics = await page.evaluate(() => {
    const se = document.scrollingElement!;
    return { scrollHeight: se.scrollHeight, innerHeight: window.innerHeight };
  });
  expect(metrics.scrollHeight).toBeLessThanOrEqual(metrics.innerHeight + 1);
});
