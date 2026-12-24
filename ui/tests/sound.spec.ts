import { expect, test, type Page } from "@playwright/test";
import type { BoardEvent } from "../src/anim.ts";
import { cuesFor } from "../src/sound.ts";
import { boot, keepAll, passIfNeeded, playFirstLegalUnit, readyEmpty } from "./helpers.ts";

const at = { p: 0, l: 0, s: 0 };
const barrier = { kind: "barrier", p: 1, l: 0, fromPct: 100, toPct: 50, broken: false } as const;

test("a step makes one sound per kind, as heavy as its hardest hit", () => {
  const events: BoardEvent[] = [
    { kind: "flip", ...at },
    { kind: "flip", ...at, s: 1 },
    { kind: "health", ...at, delta: -2 },
    { kind: "health", ...at, s: 1, delta: -5 },
    { ...barrier, delta: -3 },
  ];
  expect(cuesFor(events)).toEqual([
    { kind: "flip" },
    { kind: "hit", amount: 5 },
    { kind: "barrier", amount: 3 },
  ]);
  expect(cuesFor([{ ...barrier, delta: -3, toPct: 0, broken: true }])).toEqual([{ kind: "break" }]);
  expect(cuesFor([{ kind: "health", ...at, delta: 2 }])).toEqual([{ kind: "heal" }]);
  expect(cuesFor([])).toEqual([]);
});

/** Counts sound sources as they start: nothing is audible in a test browser. */
async function countSounds(page: Page): Promise<void> {
  await page.addInitScript(() => {
    const w = window as unknown as { soundsStarted: number };
    w.soundsStarted = 0;
    const start = AudioScheduledSourceNode.prototype.start;
    AudioScheduledSourceNode.prototype.start = function (this: AudioScheduledSourceNode, ...args) {
      w.soundsStarted++;
      return start.apply(this, args);
    };
    const startBuffer = AudioBufferSourceNode.prototype.start;
    AudioBufferSourceNode.prototype.start = function (this: AudioBufferSourceNode, ...args) {
      w.soundsStarted++;
      return startBuffer.apply(this, args);
    };
  });
}

const sounds = (page: Page) =>
  page.evaluate(() => (window as unknown as { soundsStarted: number }).soundsStarted);

async function revealAUnit(page: Page): Promise<void> {
  await page.locator("#modeSelect").selectOption("hotseat");
  await page.locator("#seedInput").fill("2");
  await page.locator("#startBtn").click();
  await keepAll(page);
  await keepAll(page);
  await passIfNeeded(page);
  await playFirstLegalUnit(page);
  await page.locator("#readyBtn").click();
  await readyEmpty(page);
  await expect(page.locator("#revealBar")).toBeVisible({ timeout: 10_000 });
}

async function walkReveal(page: Page): Promise<void> {
  const n = await page.locator("#stepList button").count();
  expect(n).toBeGreaterThan(2);
  for (let i = 1; i < n; i++) await page.locator("#revealNext").click();
  await expect(page.locator("#stepCounter")).toHaveText(`${n} / ${n}`);
}

test("the reveal has sound, and the switch in the top bar silences it for good", async ({ page }) => {
  await countSounds(page);
  await boot(page);
  await expect(page.locator("#soundToggle")).toBeChecked();
  await revealAUnit(page);
  await walkReveal(page);
  expect(await sounds(page)).toBeGreaterThan(0);

  await page.locator("#soundToggleLive").uncheck();
  await expect(page.locator("#soundVolumeLive")).toBeDisabled();
  await expect(page.locator("#soundToggle")).not.toBeChecked();
  const before = await sounds(page);
  await page.locator("#stepList button").first().click();
  await walkReveal(page);
  expect(await sounds(page)).toBe(before);

  await boot(page);
  await expect(page.locator("#soundToggle")).not.toBeChecked();
  await expect(page.locator("#soundVolume")).toBeDisabled();
});

test("sound works with animations off, and the volume is remembered", async ({ page }) => {
  await countSounds(page);
  await boot(page);
  await page.locator("#animToggle").uncheck();
  await page.locator("#soundVolume").fill("20");
  await expect(page.locator("#soundVolumeLive")).toHaveValue("20");
  await revealAUnit(page);
  const before = await sounds(page);
  await walkReveal(page);
  expect(await sounds(page)).toBeGreaterThan(before);
  await page.reload();
  await expect(page.locator("#soundVolume")).toHaveValue("20");
});
