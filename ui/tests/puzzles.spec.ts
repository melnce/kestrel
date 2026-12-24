import { readFileSync } from "node:fs";
import { fileURLToPath } from "node:url";
import { expect, test, type Page } from "@playwright/test";
import { boot, keepAll, skipReveal } from "./helpers.ts";

type Puzzle = {
  id: string;
  group: string;
  title: string;
  seat: 0 | 1;
  round: number;
  forced: boolean;
  target: number;
  replies: unknown[];
  solutions: unknown[];
  played: unknown;
  playedWins: number;
};
type K = {
  __kestrel: {
    view: (v: number) => {
      round: number;
      players: { hand: { uid: number; name: string }[] | { count: number } }[];
    };
    plans: () => unknown[][];
    setPlan: (p: number, plan: unknown) => void;
    coach: unknown;
  };
};

const SET = JSON.parse(
  readFileSync(fileURLToPath(new URL("../../puzzles/puzzles.json", import.meta.url)), "utf8"),
) as { puzzles: Puzzle[] };
const forced = SET.puzzles.find((p) => p.forced)!;
const forcedB = SET.puzzles.find((p) => p.forced && p.seat === 1)!;
const chance = SET.puzzles.find((p) => !p.forced)!;

const row = (page: Page, p: Puzzle) => page.locator(`[data-puzzle="${p.id}"]`);
const banner = (page: Page) => page.locator("#puzzleBanner");
const act = (page: Page, name: string) => banner(page).getByRole("button", { name });

async function openList(page: Page): Promise<void> {
  await boot(page);
  await page.locator("#puzzlesBtn").click();
  await expect(page.locator(".puzzle-row")).toHaveCount(SET.puzzles.length);
}

async function open(page: Page, p: Puzzle): Promise<void> {
  await openList(page);
  await row(page, p).click();
  await expect(banner(page)).toContainText(p.title);
}

async function answer(page: Page, p: Puzzle, plan: unknown): Promise<void> {
  await page.evaluate(
    ([seat, pl]) => (window as unknown as K).__kestrel.setPlan(seat as number, pl),
    [p.seat, plan] as const,
  );
  await page.locator("#readyBtn").click();
}

test("the list loads on demand and is sorted by source", async ({ page }) => {
  const asked: string[] = [];
  page.on("request", (r) => {
    if (r.url().includes("puzzles")) asked.push(r.url());
  });
  await boot(page);
  expect(asked).toEqual([]);
  await page.locator("#puzzlesBtn").click();
  for (const g of ["yours", "stream", "bots"]) {
    await expect(page.locator(`[data-group="${g}"] .puzzle-row`)).toHaveCount(
      SET.puzzles.filter((p) => p.group === g).length,
    );
  }
  expect(asked).toHaveLength(1);
  await expect(page.locator("#puzzleCount")).toHaveText(`Solved 0 of ${SET.puzzles.length}`);
  await expect(row(page, forced)).toContainText("Certain win");
  await expect(row(page, chance)).toContainText("Best chance");
  await page.locator("#puzzleBackBtn").click();
  await expect(page.locator("#startScreen")).toBeVisible();
  await expect(page.locator("#puzzleScreen")).toBeHidden();
});

test("a puzzle opens from its own seat and hides the opponent's hand", async ({ page }) => {
  await open(page, forcedB);
  await expect(banner(page)).toContainText("Find the play that wins this round whatever the opponent does.");
  await expect(page.locator("#roundNumber")).toHaveText(String(forcedB.round));
  await expect(page.locator("#botThinking")).toBeHidden();
  const { mine, theirs } = await page.evaluate((seat) => {
    const v = (window as unknown as K).__kestrel.view(-1);
    const names = (p: number) => {
      const h = v.players[p]!.hand;
      return Array.isArray(h) ? h.map((c) => c.name) : [];
    };
    return { mine: names(seat), theirs: names(1 - seat) };
  }, forcedB.seat);
  expect(theirs.length).toBeGreaterThan(0);
  const cards = page.locator("#bottomHand [data-card-name]");
  await expect(cards).toHaveCount(mine.length);
  expect((await cards.evaluateAll((els) => els.map((e) => (e as HTMLElement).dataset.cardName))).sort()).toEqual(
    [...mine].sort(),
  );
  await expect(page.locator("#topHand [data-card-name]")).toHaveCount(0);
  const top = (await page.locator("#topHand").innerHTML()).toLowerCase();
  for (const name of theirs) expect(top).not.toContain(name.toLowerCase());
  for (const id of ["#undoRoundBtn", "#saveGameBtn", "#savePositionBtn", "#showBotHandBtn"]) {
    await expect(page.locator(id)).toBeHidden();
  }
});

test("a certain win is judged after the reveal and stays solved", async ({ page }) => {
  await open(page, forced);
  await answer(page, forced, forced.solutions[0]);
  await expect(page.locator("#revealSkip")).toBeVisible();
  await expect(banner(page)).not.toContainText("Solved");
  await expect(page.locator("#app")).not.toContainText("wins against every reply");
  await skipReveal(page);
  await expect(banner(page)).toContainText("Solved. This wins against every reply.");
  await expect(page.locator("#outcomeScreen")).toBeHidden();
  await expect(page.locator("#table")).toBeVisible();

  // Stepping back and forth keeps the verdict and never leaves the round.
  await page.locator("#revealPrev").click();
  await page.locator("#revealNext").click();
  await expect(page.locator("#revealNext")).toBeDisabled();
  await expect(banner(page)).toContainText("Solved.");

  await openList(page);
  await expect(row(page, forced)).toContainText("Solved");
  await expect(page.locator("#puzzleCount")).toHaveText(`Solved 1 of ${SET.puzzles.length}`);
});

test("the play from the game fails, and Try again restores the position", async ({ page }) => {
  await open(page, forced);
  const hand = await page.locator("#bottomHand").innerText();
  await answer(page, forced, forced.played);
  await skipReveal(page);
  await expect(banner(page)).toContainText("Not a certain win. Here the opponent has an answer.");
  await act(page, "Try again").click();
  await expect(page.locator("#readyBtn")).toBeVisible();
  await expect(banner(page)).toContainText("Find the play");
  expect(await page.locator("#bottomHand").innerText()).toBe(hand);
  expect(await page.evaluate((s) => (window as unknown as K).__kestrel.plans()[s], forced.seat)).toEqual([]);
  await act(page, "All puzzles").click();
  await expect(row(page, forced)).toContainText("Tried");
  await expect(banner(page)).toBeHidden();
});

test("a best-chance puzzle counts the replies it beats", async ({ page }) => {
  await open(page, chance);
  await expect(banner(page)).toContainText("No play wins for certain here.");
  await answer(page, chance, chance.played);
  await skipReveal(page);
  await expect(banner(page)).toContainText(
    `This wins against ${chance.playedWins} of ${chance.replies.length} replies. There is a better play.`,
  );
  await act(page, "Try again").click();
  await answer(page, chance, chance.solutions[0]);
  await skipReveal(page);
  await expect(banner(page)).toContainText(`of ${chance.replies.length} replies.`);
  await expect(banner(page)).toContainText("Solved.");
});

test("reading the solution does not count as solving", async ({ page }) => {
  await open(page, forced);
  await act(page, "Show solution").click();
  const solution = page.locator("#puzzleSolution");
  await expect(solution).toContainText("Best play");
  await expect(solution).toContainText("Played in the game");
  await expect(solution.locator(".coach-play").first()).toBeVisible();
  await expect(solution).not.toContainText("bot's");
  await act(page, "Hide solution").click();
  await expect(solution).toBeHidden();
  await act(page, "Show solution").click();
  await solution.getByRole("button", { name: "Watch the best play" }).click();
  await skipReveal(page);
  await expect(banner(page)).toContainText("Solved.");
  await act(page, "All puzzles").click();
  await expect(row(page, forced)).toContainText("Solution seen");
  await expect(page.locator("#puzzleCount")).toHaveText(`Solved 0 of ${SET.puzzles.length}`);
});

test("Next puzzle moves on to an unsolved one", async ({ page }) => {
  await openList(page);
  await page.locator("#puzzleNextBtn").click();
  const first = SET.puzzles[0]!;
  await expect(banner(page)).toContainText(first.title);
  await answer(page, first, first.solutions[0]);
  await skipReveal(page);
  await act(page, "Next puzzle").click();
  await expect(banner(page)).not.toContainText(first.title);
  await expect(page.locator("#readyBtn")).toBeVisible();
});

test("a puzzle leaves no game behind", async ({ page }) => {
  const posts: string[] = [];
  page.on("request", (r) => {
    if (r.method() === "POST") posts.push(r.url());
  });
  await open(page, forced);
  await answer(page, forced, forced.solutions[0]);
  await skipReveal(page);
  expect(await page.evaluate(() => (window as unknown as K).__kestrel.coach)).toBeNull();
  await page.locator("#menuBtn").click();
  await expect(page.locator("#startScreen")).toBeVisible();
  await expect(banner(page)).toBeHidden();
  await page.locator("#cardArtToggle").click();
  await expect(page.locator("#outcomeScreen")).toBeHidden();
  await expect(page.locator("#recentBlock")).toBeHidden();
  expect(await page.evaluate(() => localStorage.getItem("kestrel.recentGames"))).toBeNull();
  expect(posts).toEqual([]);
});

test("a bot game after a puzzle plays as usual", async ({ page }) => {
  await open(page, forcedB);
  await act(page, "Show solution").click();
  await page.locator("#menuBtn").click();
  await page.locator("#vsBotPolicy").selectOption("random");
  await page.locator("#seedInput").fill("7");
  await page.locator("#startBtn").click();
  await keepAll(page);
  await expect(page.locator("#puzzleSolution")).toBeHidden();
  await expect(banner(page)).toBeHidden();
  await expect(page.locator("#undoRoundBtn")).toBeVisible();
  await expect(page.locator("#showBotHandBtn")).toBeVisible();
  await page.locator("#readyBtn").click();
  await skipReveal(page);
  await expect(page.locator("#roundNumber")).toHaveText("2");
  await expect(page.locator("#readyBtn")).toBeVisible();
});

test("a corrupt progress entry counts as empty", async ({ page }) => {
  await page.addInitScript(() => localStorage.setItem("kestrel.puzzles", '{"solved":7,"tries":[1]'));
  await openList(page);
  await expect(page.locator("#puzzleCount")).toHaveText(`Solved 0 of ${SET.puzzles.length}`);
});

for (const [w, h] of [
  [1366, 768],
  [1280, 800],
  [390, 844],
] as const) {
  test(`the banner fits at ${w}x${h}`, async ({ page }) => {
    await page.setViewportSize({ width: w, height: h });
    await open(page, chance);
    if (w > 760) {
      const over = await page.evaluate(() => {
        const d = document.documentElement;
        return [d.scrollWidth - d.clientWidth, d.scrollHeight - d.clientHeight];
      });
      expect(over).toEqual([0, 0]);
      expect((await banner(page).boundingBox())!.height).toBeLessThanOrEqual(48);
    }
    for (const id of ["#board", "#bottomHand", "#readyBtn"]) await expect(page.locator(id)).toBeVisible();
    const b = (await banner(page).boundingBox())!;
    const t = (await page.locator("#table").boundingBox())!;
    expect(b.x + b.width).toBeLessThanOrEqual(w);
    expect(b.y + b.height).toBeLessThanOrEqual(t.y + 1);
  });
}
