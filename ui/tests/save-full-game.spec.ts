import { expect, test, type Page } from "@playwright/test";
import { boot, keepAll, passIfNeeded, readyEmpty, skipReveal } from "./helpers.ts";
import type { GameView, RecordJson } from "../src/types.ts";

type ViewSnap = {
  round: number;
  hands: [number[], number[]];
  board: (number | null)[][][];
};

async function readRecord(page: Page): Promise<RecordJson> {
  return page.evaluate(() => {
    const g = (window as unknown as { __kestrel: { game: { record: () => string } | null } }).__kestrel.game;
    if (!g) throw new Error("no game");
    return JSON.parse(g.record()) as RecordJson;
  });
}

async function startVsBot(page: Page, seed = "10"): Promise<string> {
  await page.locator("#modeSelect").selectOption("vs-bot");
  await page.locator("#humanSideSelect").selectOption("a");
  await page.locator("#vsBotPolicy").selectOption("greedy");
  await page.locator("#seedInput").fill(seed);
  await page.locator("#startBtn").click();
  await keepAll(page);
  await passIfNeeded(page);
  await expect(page.locator("#readyBtn")).toBeVisible({ timeout: 20_000 });
  const rec = await readRecord(page);
  return rec.start;
}

async function playRoundVsBot(page: Page): Promise<void> {
  await readyEmpty(page);
  await expect(page.locator("#botThinking")).toBeHidden({ timeout: 60_000 });
  await expect(page.locator("#revealBar")).toBeVisible({ timeout: 15_000 });
  await skipReveal(page);
  await passIfNeeded(page);
  await expect(page.locator("#readyBtn")).toBeVisible({ timeout: 20_000 });
}

function assertFullRecord(rec: RecordJson, expectedStart: string): void {
  expect(rec.rounds.length).toBe(3);
  expect(rec.meta.from).toBeUndefined();
  expect(typeof rec.meta.seed).toBe("number");
  expect(rec.start).toBe(expectedStart);
}

async function captureView(page: Page): Promise<ViewSnap> {
  return page.evaluate(() => {
    const k = (window as unknown as { __kestrel: { view: (v: number) => GameView } }).__kestrel;
    const v = k.view(-1);
    const handUids = (p: number): number[] => {
      const h = v.players[p]!.hand;
      if (!Array.isArray(h)) return [];
      return h.map((c) => c.uid).filter((u): u is number => u != null);
    };
    const board = v.board.map((side) =>
      side.map((lane) => lane.map((u) => (u ? u.uid : null))),
    );
    return { round: v.round, hands: [handUids(0), handUids(1)] as [number[], number[]], board };
  });
}

test("vs-bot: undo round keeps full record for Save game", async ({ page }) => {
  test.setTimeout(120_000);
  await boot(page);
  const expectedStart = await startVsBot(page);
  for (let i = 0; i < 3; i++) await playRoundVsBot(page);
  await page.locator("#undoRoundBtn").click();
  await passIfNeeded(page);
  await expect(page.locator("#readyBtn")).toBeVisible({ timeout: 15_000 });
  await playRoundVsBot(page);
  assertFullRecord(await readRecord(page), expectedStart);
});

test("vs-bot: save game download after undo has full record", async ({ page }) => {
  test.setTimeout(120_000);
  await boot(page);
  const expectedStart = await startVsBot(page);
  for (let i = 0; i < 3; i++) await playRoundVsBot(page);
  await page.locator("#undoRoundBtn").click();
  await passIfNeeded(page);
  await expect(page.locator("#readyBtn")).toBeVisible({ timeout: 15_000 });
  await playRoundVsBot(page);
  const [download] = await Promise.all([page.waitForEvent("download"), page.locator("#saveGameBtn").click()]);
  const file = await download.path();
  expect(file).toBeTruthy();
  const fs = await import("node:fs/promises");
  const saved = JSON.parse(await fs.readFile(file!, "utf8")) as RecordJson;
  assertFullRecord(saved, expectedStart);
});

test("vs-bot: undo round restores same board state as before resolve", async ({ page }) => {
  test.setTimeout(120_000);
  await boot(page);
  await startVsBot(page, "5");
  await playRoundVsBot(page);
  await playRoundVsBot(page);
  const before = await captureView(page);
  await readyEmpty(page);
  await expect(page.locator("#botThinking")).toBeHidden({ timeout: 60_000 });
  await expect(page.locator("#revealBar")).toBeVisible({ timeout: 15_000 });
  await page.locator("#undoRoundBtn").click();
  await passIfNeeded(page);
  await expect(page.locator("#readyBtn")).toBeVisible({ timeout: 15_000 });
  const after = await captureView(page);
  expect(after).toEqual(before);
});