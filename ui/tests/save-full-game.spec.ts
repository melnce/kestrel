import { expect, test, type Page } from "@playwright/test";
import { boot, emptyRoundHotseat, keepAll, passIfNeeded, readyEmpty, skipReveal } from "./helpers.ts";
import type { GameView, RecordJson } from "../src/types.ts";

type ViewSnap = {
  round: number;
  hands: [number[], number[]];
  board: (number | null)[][][];
};

/** Replay/live comparison: round, deck piles, barrier HP (player “health”), units on board. */
export type GodSnap = {
  round: number;
  deckCount: [number, number];
  barrierHp: [number[], number[]];
  units: { id: string; owner: number; l: number; s: number }[];
};

export function godSnapFromView(v: GameView): GodSnap {
  const units: GodSnap["units"] = [];
  for (let owner = 0; owner < 2; owner++) {
    const side = v.board[owner]!;
    for (let l = 0; l < side.length; l++) {
      for (let s = 0; s < side[l]!.length; s++) {
        const u = side[l]![s];
        if (u) units.push({ id: u.id, owner, l, s });
      }
    }
  }
  units.sort((a, b) => a.owner - b.owner || a.l - b.l || a.s - b.s || a.id.localeCompare(b.id));
  return {
    round: v.round,
    deckCount: [v.players[0]!.deckCount, v.players[1]!.deckCount],
    barrierHp: [v.players[0]!.barriers.map((b) => b.hp), v.players[1]!.barriers.map((b) => b.hp)],
    units,
  };
}

async function readRecord(page: Page): Promise<RecordJson> {
  return page.evaluate(() => {
    const g = (window as unknown as { __kestrel: { game: { record: () => string } | null } }).__kestrel.game;
    if (!g) throw new Error("no game");
    return JSON.parse(g.record()) as RecordJson;
  });
}

async function captureGodSnap(page: Page): Promise<GodSnap> {
  return page.evaluate(() => {
    const k = (window as unknown as { __kestrel: { view: (v: number) => GameView } }).__kestrel;
    const v = k.view(-1);
    const units: { id: string; owner: number; l: number; s: number }[] = [];
    for (let owner = 0; owner < 2; owner++) {
      const side = v.board[owner]!;
      for (let l = 0; l < side.length; l++) {
        for (let s = 0; s < side[l]!.length; s++) {
          const u = side[l]![s];
          if (u) units.push({ id: u.id, owner, l, s });
        }
      }
    }
    units.sort((a, b) => a.owner - b.owner || a.l - b.l || a.s - b.s || a.id.localeCompare(b.id));
    return {
      round: v.round,
      deckCount: [v.players[0]!.deckCount, v.players[1]!.deckCount],
      barrierHp: [v.players[0]!.barriers.map((b) => b.hp), v.players[1]!.barriers.map((b) => b.hp)],
      units,
    };
  });
}

async function godSnapFromRecord(page: Page, rec: RecordJson, uptoRounds: number): Promise<GodSnap> {
  await expect(page.locator("#engineVersion")).not.toHaveText("…", { timeout: 30_000 });
  return page.evaluate(
    ({ record, upto }) => {
      const k = (window as unknown as {
        __kestrel: { Game: { fromRecord: (j: string, n: number) => { view: (v: number) => string; free: () => void } } };
      }).__kestrel;
      const g = k.Game.fromRecord(JSON.stringify(record), upto);
      const v = JSON.parse(g.view(-1)) as GameView;
      g.free();
      const units: { id: string; owner: number; l: number; s: number }[] = [];
      for (let owner = 0; owner < 2; owner++) {
        const side = v.board[owner]!;
        for (let l = 0; l < side.length; l++) {
          for (let s = 0; s < side[l]!.length; s++) {
            const u = side[l]![s];
            if (u) units.push({ id: u.id, owner, l, s });
          }
        }
      }
      units.sort((a, b) => a.owner - b.owner || a.l - b.l || a.s - b.s || a.id.localeCompare(b.id));
      return {
        round: v.round,
        deckCount: [v.players[0]!.deckCount, v.players[1]!.deckCount],
        barrierHp: [v.players[0]!.barriers.map((b) => b.hp), v.players[1]!.barriers.map((b) => b.hp)],
        units,
      };
    },
    { record: rec, upto: uptoRounds },
  );
}

async function setScrubber(page: Page, value: number): Promise<void> {
  await page.locator("#roundScrubber").evaluate((el, v) => {
    const input = el as HTMLInputElement;
    input.value = String(v);
    input.dispatchEvent(new Event("input", { bubbles: true }));
  }, value);
}

async function saveGameDownload(page: Page): Promise<RecordJson> {
  const [download] = await Promise.all([page.waitForEvent("download"), page.locator("#saveGameBtn").click()]);
  const file = await download.path();
  expect(file).toBeTruthy();
  const fs = await import("node:fs/promises");
  return JSON.parse(await fs.readFile(file!, "utf8")) as RecordJson;
}

async function loadRecordFile(page: Page, path: string): Promise<void> {
  await page.locator("#loadInput").setInputFiles(path);
  await expect(page.locator("#replayScreen")).toBeVisible({ timeout: 15_000 });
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

function assertMetaSeedDecks(rec: RecordJson): void {
  expect(rec.meta.from).toBeUndefined();
  expect(typeof rec.meta.seed).toBe("number");
  expect(Array.isArray(rec.meta.decks)).toBeTruthy();
}

function assertFullRecord(rec: RecordJson, expectedStart: string, expectedRounds: number): void {
  expect(rec.rounds.length).toBe(expectedRounds);
  assertMetaSeedDecks(rec);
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
  assertFullRecord(await readRecord(page), expectedStart, 3);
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
  const saved = await saveGameDownload(page);
  assertFullRecord(saved, expectedStart, 3);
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

test("vs-bot: save load round trip preserves end state and history", async ({ page }) => {
  test.setTimeout(180_000);
  const ROUND_COUNT = 4;
  const SCRUBBER_MAX = ROUND_COUNT + 1;

  await boot(page);
  await startVsBot(page, "12");
  await playRoundVsBot(page);
  await playRoundVsBot(page);
  await readyEmpty(page);
  await expect(page.locator("#botThinking")).toBeHidden({ timeout: 60_000 });
  await expect(page.locator("#revealBar")).toBeVisible({ timeout: 15_000 });
  await page.locator("#undoRoundBtn").click();
  await passIfNeeded(page);
  await expect(page.locator("#readyBtn")).toBeVisible({ timeout: 15_000 });
  await playRoundVsBot(page);
  await playRoundVsBot(page);

  const liveEnd = await captureGodSnap(page);
  expect(liveEnd.round).toBe(ROUND_COUNT + 1);

  const downloaded = await saveGameDownload(page);
  expect(downloaded.rounds.length).toBe(ROUND_COUNT);
  assertMetaSeedDecks(downloaded);

  const fs = await import("node:fs/promises");
  const os = await import("node:os");
  const path = await import("node:path");
  const tmp = path.join(os.tmpdir(), `kestrel-roundtrip-${Date.now()}.json`);
  await fs.writeFile(tmp, JSON.stringify(downloaded));

  await page.reload();
  await expect(page.locator("#engineVersion")).not.toHaveText("…", { timeout: 30_000 });
  await expect(page.locator("#startScreen")).toBeVisible({ timeout: 30_000 });
  await loadRecordFile(page, tmp);

  await expect(page.locator("#roundScrubber")).toHaveAttribute("max", String(SCRUBBER_MAX));
  await setScrubber(page, SCRUBBER_MAX);
  await expect(page.locator("#scrubRound")).toHaveText(String(SCRUBBER_MAX));

  const replayEnd = await godSnapFromRecord(page, downloaded, ROUND_COUNT);
  expect(replayEnd).toEqual(liveEnd);

  await page.locator("#branchModeSelect").selectOption("vs-bot");
  await page.locator("#playFromHereBtn").click();
  await passIfNeeded(page);
  await expect(page.locator("#readyBtn")).toBeVisible({ timeout: 15_000 });
  await page.locator("#historyBtn").click();
  await expect(page.locator("#historyRoundSelect option")).toHaveText([
    "Round 1",
    "Round 2",
    "Round 3",
    "Round 4",
  ]);
});

test("vs-bot: play from here then save branches record correctly", async ({ page }) => {
  test.setTimeout(180_000);

  await boot(page);
  await startVsBot(page, "12");
  for (let i = 0; i < 4; i++) await playRoundVsBot(page);

  const original = await saveGameDownload(page);
  expect(original.rounds.length).toBe(4);

  const fs = await import("node:fs/promises");
  const os = await import("node:os");
  const path = await import("node:path");
  const tmp = path.join(os.tmpdir(), `kestrel-branch-${Date.now()}.json`);
  await fs.writeFile(tmp, JSON.stringify(original));

  await page.reload();
  await expect(page.locator("#engineVersion")).not.toHaveText("…", { timeout: 30_000 });
  await expect(page.locator("#startScreen")).toBeVisible({ timeout: 30_000 });
  await loadRecordFile(page, tmp);

  await setScrubber(page, 2);
  await expect(page.locator("#scrubRound")).toHaveText("2");
  await page.locator("#branchModeSelect").selectOption("vs-bot");
  await page.locator("#playFromHereBtn").click();
  await passIfNeeded(page);
  await expect(page.locator("#readyBtn")).toBeVisible({ timeout: 15_000 });

  await playRoundVsBot(page);

  const branched = await saveGameDownload(page);
  expect(branched.rounds.length).toBe(2);
  expect(branched.rounds[0]).toEqual(original.rounds[0]);
  expect(branched.start).toBe(original.start);
  expect(branched.mulligans).toEqual(original.mulligans);
  expect(branched.meta.seed).toBe(original.meta.seed);
  expect(branched.meta.decks).toEqual(original.meta.decks);
  expect(branched.meta.from).toBeUndefined();
});

test("hot-seat: save after two rounds keeps full record", async ({ page }) => {
  await boot(page);
  await page.locator("#modeSelect").selectOption("hotseat");
  await page.locator("#seedInput").fill("4");
  await page.locator("#startBtn").click();
  await keepAll(page);
  await keepAll(page);
  const expectedStart = (await readRecord(page)).start;
  await emptyRoundHotseat(page);
  await emptyRoundHotseat(page);
  await passIfNeeded(page);
  await expect(page.locator("#roundNumber")).toHaveText("3");

  const saved = await saveGameDownload(page);
  expect(saved.rounds.length).toBe(2);
  expect(saved.meta.from).toBeUndefined();
  expect(saved.start).toBe(expectedStart);
});

test("watch: save after two rounds keeps full record", async ({ page }) => {
  test.setTimeout(180_000);
  await boot(page);
  await page.locator("#modeSelect").selectOption("watch");
  await page.locator("#policyASelect").selectOption("matrix");
  await page.locator("#policyBSelect").selectOption("greedy");
  await page.locator("#watchSpeed").evaluate((el) => {
    (el as HTMLInputElement).value = "10";
  });
  await page.locator("#seedInput").fill("9");
  await page.locator("#startBtn").click();
  await expect(page.locator("#watchStepBtn")).toBeVisible({ timeout: 30_000 });
  let expectedStart = "";
  await expect
    .poll(async () => {
      try {
        expectedStart = (await readRecord(page)).start;
        return expectedStart.length;
      } catch {
        return 0;
      }
    }, { timeout: 15_000 })
    .toBeGreaterThan(10);

  await expect
    .poll(
      async () => {
        const n = (await readRecord(page)).rounds.length;
        if (n >= 2) return true;
        const stepBtn = page.locator("#watchStepBtn");
        if (await stepBtn.isVisible()) {
          await stepBtn.click();
        } else {
          const skip = page.locator("#revealSkip");
          if (await skip.isVisible()) await skip.click();
        }
        return false;
      },
      { timeout: 120_000, message: "expected at least two resolved watch rounds" },
    )
    .toBe(true);

  await page.locator("#watchPauseBtn").click();

  let stableRounds = 0;
  await expect
    .poll(
      async () => {
        const a = (await readRecord(page)).rounds.length;
        await page.waitForTimeout(1000);
        const b = (await readRecord(page)).rounds.length;
        if (a === b && a >= 2) {
          stableRounds = a;
          return true;
        }
        return false;
      },
      { timeout: 30_000, message: "record round count stable for 1s after pause" },
    )
    .toBe(true);

  const n = stableRounds;
  expect(n).toBeGreaterThanOrEqual(2);

  await expect(page.locator("#saveGameBtn")).toBeVisible();
  const saved = await saveGameDownload(page);
  expect(saved.rounds.length).toBe(n);
  expect(saved.meta.from).toBeUndefined();
  expect(saved.start).toBe(expectedStart);
});

test("vs-bot: double undo then replay keeps round count and start", async ({ page }) => {
  test.setTimeout(180_000);
  await boot(page);
  const expectedStart = await startVsBot(page, "10");
  for (let i = 0; i < 3; i++) await playRoundVsBot(page);

  await page.locator("#undoRoundBtn").click();
  await passIfNeeded(page);
  await expect(page.locator("#readyBtn")).toBeVisible({ timeout: 15_000 });
  expect((await readRecord(page)).rounds.length).toBe(2);

  await playRoundVsBot(page);
  expect((await readRecord(page)).rounds.length).toBe(3);

  await page.locator("#undoRoundBtn").click();
  await passIfNeeded(page);
  await expect(page.locator("#readyBtn")).toBeVisible({ timeout: 15_000 });
  expect((await readRecord(page)).rounds.length).toBe(2);

  await playRoundVsBot(page);
  const finalRec = await readRecord(page);
  expect(finalRec.rounds.length).toBe(3);
  expect(finalRec.start).toBe(expectedStart);
  assertMetaSeedDecks(finalRec);
});