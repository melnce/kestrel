import { expect, test, type Page } from "@playwright/test";
import { boot, keepAll, passIfNeeded, readyEmpty, skipReveal } from "./helpers.ts";
import type { CoachFinding, CoachLimits, CoachReport } from "../src/coach.ts";
import type { Plan, Play } from "../src/types.ts";

const FAST: CoachLimits = {
  candidateRuns: 1,
  screenBatch: 8,
  screenMax: 8,
  confirmSamples: 8,
  chunk: 4,
  horizonScreen: 0,
  horizonConfirm: 0,
};

type Kestrel = {
  catalog: { cards: { id: string; name: string; kind: string; text: string; alignment: string }[] };
  game: { snapshot: () => string; record: () => string } | null;
  view: (v: number) => { round: number; phase: string; players: { legendary: string }[] };
  coach: { report: () => CoachReport; workerCount: number } | null;
  showCoachReport: (r: CoachReport) => void;
};

function kestrel(page: Page): Promise<Kestrel> {
  return page.evaluate(() => (window as unknown as { __kestrel: Kestrel }).__kestrel);
}

async function installCoachHook(page: Page, limits: CoachLimits = FAST, workers = 2): Promise<void> {
  await page.addInitScript(
    ({ limits: L, workers: W }) => {
      (window as unknown as { __kestrelCoachLimits?: CoachLimits; __kestrelCoachWorkers?: number }).__kestrelCoachLimits =
        L;
      (window as unknown as { __kestrelCoachWorkers?: number }).__kestrelCoachWorkers = W;
    },
    { limits, workers },
  );
}

async function startVsBot(
  page: Page,
  opts?: { seed?: string; side?: "a" | "b"; policy?: string; deckInfo?: "open" | "closed" },
): Promise<void> {
  await page.locator("#modeSelect").selectOption("vs-bot");
  await page.locator("#humanSideSelect").selectOption(opts?.side ?? "a");
  await page.locator("#vsBotPolicy").selectOption(opts?.policy ?? "eager");
  await page.locator("#deckInfoSelect").selectOption(opts?.deckInfo ?? "closed");
  await page.locator("#deckASelect").selectOption("king-arthur.json");
  await page.locator("#deckBSelect").selectOption("three-pigs.json");
  await page.locator("#seedInput").fill(opts?.seed ?? "3");
  await page.locator("#startBtn").click();
  await keepAll(page);
  await passIfNeeded(page);
  await expect(page.locator("#readyBtn")).toBeVisible({ timeout: 30_000 });
}

async function playVsBotRound(page: Page): Promise<boolean> {
  await readyEmpty(page);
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

function spellOnChar(hand: number, p: number, l: number, s: number): Play {
  return { play: "spell", hand, targets: [{ t: "char", p, l, s }], choices: [] };
}

function spellOnBarrier(hand: number, p: number, l: number): Play {
  return { play: "spell", hand, targets: [{ t: "barrier", p, l }], choices: [] };
}

function finding(partial: Partial<CoachFinding> & Pick<CoachFinding, "round" | "kind" | "played" | "better">): CoachFinding {
  return {
    snapshot: "",
    playedWin: 0.49,
    betterWin: 0.76,
    diff: 0.27,
    se: 0.01,
    samples: 8,
    ...partial,
  };
}

test.describe("coach panel", () => {
  test.describe.configure({ timeout: 120_000 });

  test("finished vs-bot game shows the panel, progress, then done", async ({ page }) => {
    test.setTimeout(180_000);
    await installCoachHook(page, FAST, 2);
    await boot(page);
    await page.evaluate(({ limits, workers }) => {
      const w = window as unknown as { __kestrelCoachLimits?: CoachLimits; __kestrelCoachWorkers?: number };
      w.__kestrelCoachLimits = limits;
      w.__kestrelCoachWorkers = workers;
    }, { limits: FAST, workers: 2 });
    await startVsBot(page, { seed: "3" });
    await playUntilOutcome(page);
    const panel = page.locator("#coachPanel");
    await expect(panel).toBeVisible();
    await expect(panel).toContainText("Your costly turns");
    await expect(panel).toContainText(/Checking your turns: \d+ of \d+|Checked \d+ of \d+/);
    await expect(panel).toHaveAttribute("data-coach-state", "done", { timeout: 120_000 });
    await expect(panel).toContainText("done");
    await expect(panel).toContainText("Win chances come from the bot playing both sides");
  });

  test("made-up report: missed win first, wording, dimmed identical plays, at most 5 cards", async ({ page }) => {
    await installCoachHook(page);
    await boot(page);
    await startVsBot(page, { seed: "3" });
    await expect(page.locator("#readyBtn")).toBeVisible();

    const built = await page.evaluate(() => {
      const k = (window as unknown as { __kestrel: Kestrel }).__kestrel;
      const cards = k.catalog.cards;
      const gargoyle = cards.find((c) => c.id === "gargoyle");
      const strike = cards.find((c) => c.id === "lightning-strike");
      const pig = cards.find((c) => c.id === "bagheera") ?? cards.find((c) => c.kind !== "spell");
      if (!gargoyle || !strike || !pig) throw new Error("missing catalog cards");
      const snap = {
        version: 1,
        cards: [gargoyle.id, strike.id, pig.id],
        locations: ["<none>", "<none>", "<none>"],
        state: {
          board: [
            [
              [null, null, null],
              [null, null, null],
              [null, { uid: 50, card: 0, owner: 0, power: 1, health: 4, damage: 0, traits: {}, moved_this_round: false }, null],
            ],
            [
              [null, null, null],
              [null, null, null],
              [null, null, null],
            ],
          ],
          players: [
            {
              hand: [
                { uid: 10, card: 2, cost_delta: 0, temporary: false, discard_before_combat: null, muted: false },
                { uid: 11, card: 1, cost_delta: 0, temporary: false, discard_before_combat: null, muted: false },
              ],
            },
            { hand: [] },
          ],
        },
      };
      return { snapshot: JSON.stringify(snap), names: { gargoyle: gargoyle.name, strike: strike.name, pig: pig.name } };
    });

    const same = unitPlay(10, 0, 1);
    const betterExtra = spellOnChar(11, 0, 2, 1);
    const barrierSpell = spellOnBarrier(11, 1, 0);
    const snapshot = built.snapshot;
    const findings: CoachFinding[] = [
      finding({
        round: 5,
        kind: "misplay",
        played: [same],
        better: [same, betterExtra],
        snapshot,
        playedWin: 0.49,
        betterWin: 0.76,
      }),
      finding({
        round: 9,
        kind: "missed-win",
        played: [],
        better: [barrierSpell],
        snapshot,
        playedWin: 0.1,
        betterWin: 0.99,
      }),
      finding({ round: 2, kind: "misplay", played: [same], better: [betterExtra], snapshot, playedWin: 0.4, betterWin: 0.5 }),
      finding({ round: 3, kind: "misplay", played: [same], better: [betterExtra], snapshot, playedWin: 0.3, betterWin: 0.39 }),
      finding({ round: 4, kind: "misplay", played: [same], better: [betterExtra], snapshot, playedWin: 0.2, betterWin: 0.28 }),
      finding({ round: 6, kind: "misplay", played: [same], better: [betterExtra], snapshot, playedWin: 0.1, betterWin: 0.16 }),
    ];
    const report: CoachReport = {
      findings,
      turns: [9, 5, 2, 3, 4, 6].map((round) => ({ round, win: 0.4 })),
      checked: 12,
      total: 12,
      done: true,
    };

    await page.evaluate((r) => {
      (window as unknown as { __kestrel: Kestrel }).__kestrel.showCoachReport(r);
    }, report);

    const panel = page.locator("#coachPanel");
    await expect(panel).toBeVisible();
    await expect(panel).toContainText("Your costly turns");
    await expect(panel).toContainText("done");
    const cards = panel.locator(".coach-finding");
    await expect(cards).toHaveCount(5);
    await expect(cards.first()).toContainText("Round 9: you missed a win");
    await expect(cards.nth(1)).toContainText("Round 5: 49% → 76%");
    await expect(cards.nth(1)).toContainText("win chance");
    await expect(cards.nth(1)).toContainText("-27");
    await expect(cards.first()).toContainText("nothing");
    await expect(cards.first()).toContainText(`on the bot's lane 1 barrier`);
    await expect(cards.nth(1)).toContainText(`on ${built.names.gargoyle}, lane 3`);
    await expect(cards.nth(1)).toContainText("lane 1, space 2");
    await expect(cards.nth(1).locator(".coach-play.dimmed")).toHaveCount(2);
    await expect(panel).not.toContainText("Round 6:");
  });

  test("Show turn opens that round and Back to game keeps the panel", async ({ page }) => {
    await installCoachHook(page);
    await boot(page);
    await startVsBot(page, { seed: "3" });
    await expect(page.locator("#readyBtn")).toBeVisible();
    const over = await playVsBotRound(page);
    expect(over).toBe(false);
    await expect(page.locator("#roundNumber")).not.toHaveText("1");

    const round = await page.evaluate(() => {
      const k = (window as unknown as { __kestrel: Kestrel }).__kestrel;
      const rec = JSON.parse(k.game!.record()) as { rounds: unknown[] };
      return rec.rounds.length;
    });

    const report: CoachReport = {
      findings: [
        finding({
          round,
          kind: "misplay",
          played: [],
          better: [unitPlay(1, 0, 0)],
          snapshot: "{}",
          playedWin: 0.4,
          betterWin: 0.7,
        }),
      ],
      turns: [{ round, win: 0.4 }],
      checked: 1,
      total: 1,
      done: true,
    };
    await page.evaluate((r) => {
      (window as unknown as { __kestrel: Kestrel }).__kestrel.showCoachReport(r);
    }, report);

    await expect(page.locator("#coachPanel .coach-finding")).toHaveCount(1);
    await page.locator(".coach-show-turn").click();
    await expect(page.locator("#historyBackBtn")).toBeVisible();
    await expect(page.locator("#historyRoundSelect option:checked")).toHaveText(new RegExp(`Round ${round}`));
    await expect(page.locator("#stepCounter")).toHaveText(/^1 \/ /);
    await page.locator("#historyBackBtn").click();
    await expect(page.locator("#outcomeScreen")).toBeVisible();
    await expect(page.locator("#coachPanel")).toBeVisible();
    await expect(page.locator("#coachPanel .coach-finding")).toHaveCount(1);
    await expect(page.locator("#coachPanel")).toContainText(`Round ${round}:`);
  });

  test("Play it again starts at that round with the same sides", async ({ page }) => {
    await installCoachHook(page);
    await boot(page);
    await startVsBot(page, { seed: "3", side: "b", policy: "eager", deckInfo: "open" });
    await expect(page.locator("#readyBtn")).toBeVisible();
    await playVsBotRound(page);
    if (!(await page.locator("#outcomeScreen").isVisible())) {
      await playVsBotRound(page);
    }
    if (await page.locator("#outcomeScreen").isVisible()) {
      /* already over — panel hook still works */
    } else {
      await expect(page.locator("#readyBtn")).toBeVisible();
    }

    const recRounds = await page.evaluate(() => {
      const k = (window as unknown as { __kestrel: Kestrel }).__kestrel;
      return (JSON.parse(k.game!.record()) as { rounds: unknown[] }).rounds.length;
    });
    expect(recRounds).toBeGreaterThanOrEqual(1);
    const targetRound = recRounds >= 2 ? 2 : 1;

    await page.evaluate((round) => {
      const k = (window as unknown as { __kestrel: Kestrel }).__kestrel;
      k.showCoachReport({
        findings: [
          {
            round,
            kind: "misplay",
            played: [],
            better: [{ play: "unit", hand: 1, l: 0, s: 0, targets: [], choices: [] }],
            snapshot: "{}",
            playedWin: 0.4,
            betterWin: 0.7,
            diff: 0.3,
            se: 0.01,
            samples: 4,
          },
        ],
        turns: [{ round, win: 0.4 }],
        checked: 1,
        total: 1,
        done: true,
      });
    }, targetRound);

    await page.locator(".coach-play-again").click();
    await expect(page.locator("#outcomeScreen")).toBeHidden();
    await expect(page.locator("#table")).toBeVisible();
    if (await page.locator("#keepAllBtn").isVisible()) {
      await keepAll(page);
      await passIfNeeded(page);
    }
    await expect(page.locator("#roundNumber")).toHaveText(String(targetRound), { timeout: 15_000 });
    await expect(page.locator("#modeLabel")).toContainText("vs-bot");
    await expect(page.locator("#modeLabel")).toContainText("open");
    await expect(page.locator("#showBotHandBtn")).toBeVisible();
    const humanSeat = await page.evaluate(() => {
      const k = (window as unknown as { __kestrel: Kestrel }).__kestrel;
      const v = k.view(-1);
      return { round: v.round, legendaryB: v.players[1]!.legendary };
    });
    expect(humanSeat.round).toBe(targetRound);
  });

  test("undo mid-game and undo after game over drop that round's finding", async ({ page }) => {
    await installCoachHook(page);
    await boot(page);
    await startVsBot(page, { seed: "3" });
    await expect(page.locator("#readyBtn")).toBeVisible();
    await playVsBotRound(page);
    await expect(page.locator("#readyBtn")).toBeVisible();
    const afterOne = await page.evaluate(() => {
      const k = (window as unknown as { __kestrel: Kestrel }).__kestrel;
      const rec = JSON.parse(k.game!.record()) as { rounds: unknown[] };
      return { rounds: rec.rounds.length, coachTurns: k.coach?.report().turns.map((t) => t.round) ?? [] };
    });
    expect(afterOne.rounds).toBe(1);
    expect(afterOne.coachTurns).toEqual([1]);

    await page.locator("#undoRoundBtn").click();
    await expect(page.locator("#readyBtn")).toBeVisible();
    const afterUndo = await page.evaluate(() => {
      const k = (window as unknown as { __kestrel: Kestrel }).__kestrel;
      return {
        rounds: (JSON.parse(k.game!.record()) as { rounds: unknown[] }).rounds.length,
        coachTurns: k.coach?.report().turns.map((t) => t.round) ?? [],
      };
    });
    expect(afterUndo.rounds).toBe(0);
    expect(afterUndo.coachTurns.every((r) => r < 1)).toBe(true);

    await playUntilOutcome(page);
    await expect(page.locator("#outcomeScreen")).toBeVisible();
    const lastRound = await page.evaluate(() => {
      const k = (window as unknown as { __kestrel: Kestrel }).__kestrel;
      const rec = JSON.parse(k.game!.record()) as { rounds: unknown[] };
      return rec.rounds.length;
    });
    await page.evaluate((round) => {
      const k = (window as unknown as { __kestrel: Kestrel }).__kestrel;
      const extra: CoachFinding = {
        round,
        kind: "misplay",
        played: [],
        better: [{ play: "unit", hand: 1, l: 0, s: 0, targets: [], choices: [] }],
        snapshot: "{}",
        playedWin: 0.2,
        betterWin: 0.8,
        diff: 0.6,
        se: 0.01,
        samples: 4,
      };
      const cur = k.coach?.report() ?? { findings: [], turns: [], checked: 0, total: 0, done: true };
      k.showCoachReport({
        ...cur,
        findings: [...cur.findings.filter((f) => f.round !== round), extra],
        done: true,
        total: Math.max(cur.total, 1),
        checked: Math.max(cur.checked, 1),
      });
    }, lastRound);
    await expect(page.locator("#coachPanel")).toContainText(`Round ${lastRound}:`);
    await page.locator("#undoRoundBtn").click();
    await expect(page.locator("#outcomeScreen")).toBeHidden();
    await expect(page.locator("#table")).toBeVisible();
    await expect(page.locator("#coachPanel")).toBeHidden();
    const afterOverUndo = await page.evaluate(() => {
      const k = (window as unknown as { __kestrel: Kestrel }).__kestrel;
      return k.coach?.report() ?? { findings: [], turns: [], checked: 0, total: 0, done: false };
    });
    expect(afterOverUndo.findings.every((f) => f.round < lastRound)).toBe(true);
    expect(afterOverUndo.turns.every((t) => t.round < lastRound)).toBe(true);
    expect(afterOverUndo.done).toBe(false);
  });

  test("nothing of the coach is visible or in the DOM text before game over", async ({ page }) => {
    await installCoachHook(page);
    await boot(page);
    await startVsBot(page, { seed: "3" });
    await expect(page.locator("#readyBtn")).toBeVisible();
    await playVsBotRound(page);
    await expect(page.locator("#outcomeScreen")).toBeHidden();
    await expect(page.locator("#coachPanel")).toBeHidden();
    expect((await page.locator("#coachPanel").innerHTML()).trim()).toBe("");
    await expect(page.getByText("Your costly turns")).toHaveCount(0);
    await expect(page.getByText(/Checking your turns/)).toHaveCount(0);
    await expect(page.getByText("No costly turns found")).toHaveCount(0);
    const body = (await page.locator("#table").innerText()) + (await page.locator("#planPanel").innerText());
    expect(body).not.toMatch(/costly turns|Checking your turns|win chance/i);
  });

  test("setting off creates no coach worker; hot-seat and watch have no panel", async ({ page }) => {
    await installCoachHook(page);
    await boot(page);
    await expect(page.locator("#coachToggle")).toBeChecked();
    await page.locator("#coachToggle").uncheck();
    await startVsBot(page, { seed: "3" });
    await playVsBotRound(page);
    const off = await page.evaluate(() => {
      const k = (window as unknown as { __kestrel: Kestrel }).__kestrel;
      return { coach: k.coach, workers: k.coach?.workerCount ?? 0 };
    });
    expect(off.coach).toBeNull();
    expect(off.workers).toBe(0);

    await page.locator("#menuBtn").click();
    await expect(page.locator("#startScreen")).toBeVisible();
    await page.locator("#coachToggle").check();

    await page.locator("#modeSelect").selectOption("hotseat");
    await page.locator("#seedInput").fill("1");
    await page.locator("#startBtn").click();
    await keepAll(page);
    await keepAll(page);
    await readyEmpty(page);
    await readyEmpty(page);
    await skipReveal(page);
    const hot = await page.evaluate(() => (window as unknown as { __kestrel: Kestrel }).__kestrel.coach);
    expect(hot).toBeNull();
    await expect(page.locator("#coachPanel")).toBeHidden();
    expect((await page.locator("#coachPanel").innerHTML()).trim()).toBe("");

    await passIfNeeded(page);
    await page.locator("#menuBtn").click();
    await expect(page.locator("#startScreen")).toBeVisible();
    await page.locator("#modeSelect").selectOption("watch");
    await page.locator("#policyASelect").selectOption("eager");
    await page.locator("#policyBSelect").selectOption("random");
    await page.locator("#watchSpeed").evaluate((el) => {
      (el as HTMLInputElement).value = "10";
    });
    await page.locator("#seedInput").fill("3");
    await page.locator("#startBtn").click();
    await expect(page.locator("#outcomeScreen")).toBeVisible({ timeout: 60_000 });
    await expect(page.locator("#coachPanel")).toBeHidden();
    expect((await page.locator("#coachPanel").innerHTML()).trim()).toBe("");
    const watch = await page.evaluate(() => (window as unknown as { __kestrel: Kestrel }).__kestrel.coach);
    expect(watch).toBeNull();
  });

  test("starting a new game while the coach runs disposes it, and no late result appears", async ({ page }) => {
    await installCoachHook(page, {
      candidateRuns: 3,
      screenBatch: 16,
      screenMax: 64,
      confirmSamples: 128,
      chunk: 4,
    });
    await boot(page);
    await startVsBot(page, { seed: "3" });
    await playVsBotRound(page);
    const hadCoach = await page.evaluate(() => (window as unknown as { __kestrel: Kestrel }).__kestrel.coach != null);
    expect(hadCoach).toBe(true);
    await page.locator("#menuBtn").click();
    await expect(page.locator("#startScreen")).toBeVisible();
    await page.locator("#modeSelect").selectOption("vs-bot");
    await page.locator("#seedInput").fill("4");
    await page.locator("#startBtn").click();
    await keepAll(page);
    await passIfNeeded(page);
    await page.waitForTimeout(1500);
    await expect(page.locator("#outcomeScreen")).toBeHidden();
    await expect(page.locator("#coachPanel")).toBeHidden();
    expect((await page.locator("#coachPanel").innerHTML()).trim()).toBe("");
    await expect(page.getByText("Your costly turns")).toHaveCount(0);
    const body = await page.locator("#table").innerText();
    expect(body).not.toMatch(/costly turns|Checking your turns/i);
  });
});
