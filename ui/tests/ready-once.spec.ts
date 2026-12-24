import { expect, test, type Page } from "@playwright/test";
import { readFileSync } from "node:fs";
import { fileURLToPath } from "node:url";
import { boot, keepAll, passIfNeeded, skipReveal } from "./helpers.ts";
import type { CoachFinding, CoachLimits, CoachReport, CoachSample } from "../src/coach.ts";
import type { Plan, Play } from "../src/types.ts";

type Kestrel = {
  game: { record: () => string } | null;
  view: (v: number) => { round: number; phase: string };
  setPlan: (p: 0 | 1, plan: Plan) => void;
  showCoachReport: (r: CoachReport) => void;
};

type HoldWin = Window & {
  __kestrel: Kestrel;
  __kestrelHoldBotPlan?: Promise<void>;
  __kestrelReleaseBotPlan?: (err?: string) => void;
};

type Puzzle = {
  id: string;
  forced: boolean;
  seat: 0 | 1;
  solutions: Plan[];
};

const SET = JSON.parse(
  readFileSync(fileURLToPath(new URL("../../puzzles/puzzles.json", import.meta.url)), "utf8"),
) as { puzzles: Puzzle[] };
const forced = SET.puzzles.find((p) => p.forced)!;

const FAST: CoachLimits = {
  candidateRuns: 1,
  screenBatch: 4,
  screenMax: 4,
  confirmSamples: 4,
  chunk: 4,
  horizonScreen: 0,
  horizonConfirm: 0,
};

async function armBotHold(page: Page): Promise<void> {
  await page.evaluate(() => {
    const w = window as unknown as HoldWin;
    w.__kestrelHoldBotPlan = new Promise<void>((resolve, reject) => {
      w.__kestrelReleaseBotPlan = (err) => (err ? reject(new Error(err)) : resolve());
    });
  });
}

async function releaseBotHold(page: Page, err?: string): Promise<void> {
  await page.evaluate((e) => {
    (window as unknown as HoldWin).__kestrelReleaseBotPlan?.(e);
  }, err);
}

async function recordRounds(page: Page): Promise<{ length: number; plans: Plan[][] }> {
  return page.evaluate(() => {
    const g = (window as unknown as HoldWin).__kestrel.game;
    if (!g) return { length: 0, plans: [] };
    const rounds = (JSON.parse(g.record()) as { rounds: Plan[][] }).rounds;
    return { length: rounds.length, plans: rounds };
  });
}

async function startVsBot(page: Page, seed = "3"): Promise<void> {
  await page.locator("#modeSelect").selectOption("vs-bot");
  await page.locator("#humanSideSelect").selectOption("a");
  await page.locator("#vsBotPolicy").selectOption("eager");
  await page.locator("#deckInfoSelect").selectOption("closed");
  await page.locator("#deckASelect").selectOption("king-arthur.json");
  await page.locator("#deckBSelect").selectOption("three-pigs.json");
  await page.locator("#seedInput").fill(seed);
  await page.locator("#startBtn").click();
  await keepAll(page);
  await passIfNeeded(page);
  await expect(page.locator("#readyBtn")).toBeVisible({ timeout: 30_000 });
}

async function installCoachHook(page: Page): Promise<void> {
  await page.addInitScript((limits: CoachLimits) => {
    const w = window as unknown as { __kestrelCoachLimits?: CoachLimits; __kestrelCoachWorkers?: number };
    w.__kestrelCoachLimits = limits;
    w.__kestrelCoachWorkers = 2;
  }, FAST);
}

async function playVsBotRound(page: Page): Promise<boolean> {
  await expect(page.locator("#readyBtn")).toBeVisible({ timeout: 10_000 });
  await page.locator("#readyBtn").click();
  await expect(page.locator("#botThinking")).toBeHidden({ timeout: 60_000 });
  const outcome = page.locator("#outcomeScreen");
  const skip = page.locator("#revealSkip");
  await expect.poll(async () => (await outcome.isVisible()) || (await skip.isEnabled()), { timeout: 30_000 }).toBe(true);
  if (await outcome.isVisible()) return true;
  await skip.click();
  await passIfNeeded(page);
  return await outcome.isVisible();
}

async function playUntilOutcome(page: Page): Promise<void> {
  for (let i = 0; i < 40; i++) {
    if (await page.locator("#outcomeScreen").isVisible()) return;
    if (await page.locator("#keepAllBtn").isVisible()) {
      await page.locator("#keepAllBtn").click();
      await passIfNeeded(page);
      continue;
    }
    if (await page.locator("#readyBtn").isVisible()) {
      if (await playVsBotRound(page)) return;
      continue;
    }
    if (await page.locator("#revealSkip").isEnabled()) {
      await page.locator("#revealSkip").click();
      await passIfNeeded(page);
      continue;
    }
    await page.waitForTimeout(80);
  }
  await expect(page.locator("#outcomeScreen")).toBeVisible({ timeout: 5_000 });
}

function unitPlay(hand: number, l: number, s: number): Play {
  return { play: "unit", hand, l, s, targets: [], choices: [] };
}

function dummySamples(v: number, end: number, n: number): CoachSample[] {
  return Array.from({ length: n }, () => ({ v, won: false, lost: false, end }));
}

function finding(
  partial: Partial<CoachFinding> & Pick<CoachFinding, "round" | "kind" | "played" | "better">,
): CoachFinding {
  return {
    snapshot: "",
    playedWin: 0.49,
    betterWin: 0.82,
    diff: 0.33,
    se: 0.01,
    samples: 4,
    ...partial,
  };
}

async function overlayFinding(page: Page, rounds: number[]): Promise<void> {
  const findings = rounds.map((round, i) =>
    finding({
      round,
      kind: "misplay",
      played: [],
      better: [unitPlay(1, 0, i)],
      playedWin: 0.49,
      betterWin: 0.82,
      diff: 0.33,
      se: 0.01,
      samples: 4,
      playedSamples: dummySamples(0.49, 0.49, 4),
      betterSamples: dummySamples(0.82, 0.82, 4),
    }),
  );
  await page.evaluate(
    (r) => {
      (window as unknown as HoldWin).__kestrel.showCoachReport(r);
    },
    {
      findings,
      turns: findings.map((f) => ({ round: f.round, win: f.playedWin })),
      checked: findings.length,
      total: findings.length,
      done: true,
    } satisfies CoachReport,
  );
}

async function collectPageErrors(page: Page): Promise<string[]> {
  const errors: string[] = [];
  page.on("pageerror", (e) => errors.push(e.message));
  page.on("console", (msg) => {
    if (msg.type() === "error") errors.push(msg.text());
  });
  return errors;
}

function planningErrors(errors: string[]): string[] {
  return errors.filter((e) => /not in planning/i.test(e));
}

async function tryAgain(page: Page, round?: number): Promise<void> {
  const btn =
    round != null ? page.locator(`.coach-play-again[data-round="${round}"]`) : page.locator(".coach-play-again").first();
  await btn.click();
  if (await page.locator("#keepAllBtn").isVisible()) {
    await keepAll(page);
    await passIfNeeded(page);
  }
  await expect(page.locator("#readyBtn")).toBeVisible({ timeout: 15_000 });
}

test.describe("ready once", () => {
  test.describe.configure({ timeout: 90_000 });

  test("two Reveal presses 150 ms apart while the bot thinks: one round in the record", async ({ page }) => {
    await boot(page);
    await armBotHold(page);
    await startVsBot(page);
    await expect(page.locator("#botThinking")).toBeVisible();
    const ready = page.locator("#readyBtn");
    await ready.click();
    await page.waitForTimeout(150);
    await ready.dispatchEvent("click");
    await releaseBotHold(page);
    await expect(page.locator("#botThinking")).toBeHidden({ timeout: 30_000 });
    await expect(page.locator("#revealSkip")).toBeEnabled({ timeout: 15_000 });
    const rec = await recordRounds(page);
    expect(rec.length, `second round plan=${JSON.stringify(rec.plans[1] ?? null)}`).toBe(1);
    await skipReveal(page);
    await passIfNeeded(page);
    await expect(page.locator("#readyBtn")).toBeVisible();
    await expect(page.locator("#roundNumber")).toHaveText("2");
    expect((await recordRounds(page)).length).toBe(1);
  });

  test("Reveal while the bot thinks, then Back to my costly turns: no page error", async ({ page }) => {
    const errors = await collectPageErrors(page);
    await installCoachHook(page);
    await boot(page);
    await startVsBot(page);
    await playUntilOutcome(page);
    await expect(page.locator("#outcomeScreen")).toBeVisible();
    const recRounds = (await recordRounds(page)).length;
    expect(recRounds).toBeGreaterThanOrEqual(1);
    const target = recRounds >= 2 ? 2 : 1;
    await overlayFinding(page, [target]);
    await armBotHold(page);
    await tryAgain(page, target);
    await expect(page.locator("#botThinking")).toBeVisible();
    await page.locator("#readyBtn").click();
    await page.locator("#backToReviewBtn").click();
    await expect(page.locator("#outcomeScreen")).toBeVisible();
    await releaseBotHold(page);
    await page.waitForTimeout(400);
    await expect(page.locator("#outcomeScreen")).toBeVisible();
    await expect(page.locator("#coachPanel")).toBeVisible();
    await expect(page.locator(".coach-finding")).toHaveCount(1);
    expect(planningErrors(errors)).toEqual([]);
  });

  test("stale Reveal after Back then Try again on another turn stays in planning", async ({ page }) => {
    const errors = await collectPageErrors(page);
    await installCoachHook(page);
    await boot(page);
    await startVsBot(page);
    await playUntilOutcome(page);
    const recRounds = (await recordRounds(page)).length;
    expect(recRounds).toBeGreaterThanOrEqual(2);
    const a = 1;
    const b = recRounds >= 3 ? 2 : recRounds;
    await overlayFinding(page, [a, b]);
    await armBotHold(page);
    await tryAgain(page, a);
    await expect(page.locator("#botThinking")).toBeVisible();
    await page.locator("#readyBtn").click();
    await page.locator("#backToReviewBtn").click();
    await expect(page.locator("#outcomeScreen")).toBeVisible();
    await tryAgain(page, b);
    await expect(page.locator("#roundNumber")).toHaveText(String(b));
    await expect(page.locator("#readyBtn")).toBeVisible();
    await releaseBotHold(page);
    await page.waitForTimeout(400);
    await expect(page.locator("#readyBtn")).toBeVisible();
    await expect(page.locator("#revealBar")).toBeHidden();
    await expect(page.locator("#roundNumber")).toHaveText(String(b));
    expect((await recordRounds(page)).length).toBe(b - 1);
    expect(planningErrors(errors)).toEqual([]);
  });

  test("Undo round after Reveal while thinking does not resolve the restored turn", async ({ page }) => {
    const errors = await collectPageErrors(page);
    await boot(page);
    await startVsBot(page);
    await page.locator("#readyBtn").click();
    await expect(page.locator("#botThinking")).toBeHidden({ timeout: 30_000 });
    await expect(page.locator("#revealSkip")).toBeEnabled();
    await armBotHold(page);
    await skipReveal(page);
    await passIfNeeded(page);
    await expect(page.locator("#readyBtn")).toBeVisible();
    await expect(page.locator("#roundNumber")).toHaveText("2");
    expect((await recordRounds(page)).length).toBe(1);
    await expect(page.locator("#botThinking")).toBeVisible();
    await page.locator("#readyBtn").click();
    await page.locator("#undoRoundBtn").click();
    await expect(page.locator("#readyBtn")).toBeVisible();
    await expect(page.locator("#roundNumber")).toHaveText("1");
    await releaseBotHold(page);
    await page.waitForTimeout(400);
    await expect(page.locator("#readyBtn")).toBeVisible();
    await expect(page.locator("#revealBar")).toBeHidden();
    expect((await recordRounds(page)).length).toBe(0);
    expect(planningErrors(errors)).toEqual([]);
  });

  test("Start screen then a new game after Reveal while thinking stays in planning", async ({ page }) => {
    const errors = await collectPageErrors(page);
    await boot(page);
    await armBotHold(page);
    await startVsBot(page, "3");
    await expect(page.locator("#botThinking")).toBeVisible();
    await page.locator("#readyBtn").click();
    await page.locator("#menuBtn").click();
    await expect(page.locator("#startScreen")).toBeVisible();
    await page.locator("#seedInput").fill("5");
    await page.locator("#startBtn").click();
    await keepAll(page);
    await passIfNeeded(page);
    await expect(page.locator("#readyBtn")).toBeVisible({ timeout: 30_000 });
    await expect(page.locator("#roundNumber")).toHaveText("1");
    await releaseBotHold(page);
    await page.waitForTimeout(400);
    await expect(page.locator("#readyBtn")).toBeVisible();
    await expect(page.locator("#revealBar")).toBeHidden();
    expect((await recordRounds(page)).length).toBe(0);
    expect(planningErrors(errors)).toEqual([]);
  });

  test("puzzle: two Reveal clicks play the answer once", async ({ page }) => {
    const errors = await collectPageErrors(page);
    await boot(page);
    await page.locator("#puzzlesBtn").click();
    await page.locator(`[data-puzzle="${forced.id}"]`).click();
    await expect(page.locator("#readyBtn")).toBeVisible();
    await page.evaluate(
      ([seat, plan]) => (window as unknown as HoldWin).__kestrel.setPlan(seat as 0 | 1, plan as Plan),
      [forced.seat, forced.solutions[0]] as const,
    );
    await page.locator("#readyBtn").evaluate((el) => {
      (el as HTMLButtonElement).click();
      (el as HTMLButtonElement).click();
    });
    await expect(page.locator("#revealSkip")).toBeVisible({ timeout: 10_000 });
    const tries = await page.evaluate(() => {
      const raw = localStorage.getItem("kestrel.puzzles");
      const p = raw ? (JSON.parse(raw) as { tries?: Record<string, number> }) : {};
      return p.tries ?? {};
    });
    expect(tries[forced.id], `tries=${JSON.stringify(tries)}`).toBe(1);
    expect(planningErrors(errors)).toEqual([]);
  });

  test("bot plan failed: Reveal can be pressed again", async ({ page }) => {
    await boot(page);
    await armBotHold(page);
    await startVsBot(page);
    await expect(page.locator("#botThinking")).toBeVisible();
    await page.locator("#readyBtn").click();
    await releaseBotHold(page, "bot failed");
    await expect(page.locator("#errBanner")).toBeVisible();
    await expect(page.locator("#errBanner")).toContainText("bot failed");
    await expect(page.locator("#readyBtn")).toBeEnabled();
    await armBotHold(page);
    await page.locator("#readyBtn").click();
    await releaseBotHold(page);
    await expect(page.locator("#botThinking")).toBeHidden({ timeout: 30_000 });
    await expect(page.locator("#revealSkip")).toBeEnabled({ timeout: 15_000 });
    expect((await recordRounds(page)).length).toBe(1);
  });

  test("an accepted Reveal disables the button and says the round will reveal", async ({ page }) => {
    await boot(page);
    await armBotHold(page);
    await startVsBot(page);
    await expect(page.locator("#botThinking")).toBeVisible();
    await expect(page.locator("#botThinking")).toHaveText("Bot is thinking…");
    const ready = page.locator("#readyBtn");
    await expect(ready).toHaveText("Reveal");
    await ready.click();
    await expect(ready).toBeDisabled();
    await expect(ready).toHaveText("Reveal");
    await expect(page.locator("#botThinking")).toContainText("Bot is thinking, then the round reveals");
    await releaseBotHold(page);
    await expect(page.locator("#revealSkip")).toBeEnabled({ timeout: 15_000 });
  });
});
