import { readFileSync, readdirSync } from "node:fs";
import { dirname, join } from "node:path";
import { fileURLToPath } from "node:url";
import { expect, test, type Page } from "@playwright/test";
import { humanPlaces, laneName, placeName } from "../src/places.ts";
import type { CoachFinding, CoachReport } from "../src/coach.ts";
import type { Plan, Play, Target } from "../src/types.ts";
import {
  boot,
  keepAll,
  passIfNeeded,
  playFirstLegalUnit,
  readyEmpty,
  skipReveal,
} from "./helpers.ts";

const SRC = join(dirname(fileURLToPath(import.meta.url)), "../src");

const ZERO_PLACE = /\bL0\b|\bS0\b/;

function srcFiles(): { name: string; text: string }[] {
  return readdirSync(SRC)
    .filter((n) => n.endsWith(".ts") || n.endsWith(".css"))
    .map((name) => ({ name, text: readFileSync(join(SRC, name), "utf8") }));
}

function shown(l: number, s: number): string {
  return placeName(l, s);
}

async function visiblePlaceText(page: Page, root: string): Promise<string> {
  return page.locator(root).evaluate((el) => {
    const bits: string[] = [el.textContent ?? ""];
    for (const n of el.querySelectorAll("[aria-label], [title]")) {
      bits.push(n.getAttribute("aria-label") ?? "", n.getAttribute("title") ?? "");
    }
    return bits.join("\n");
  });
}

async function assertNoZeroPlaces(page: Page, root: string): Promise<void> {
  const text = await visiblePlaceText(page, root);
  expect(text, root).not.toMatch(ZERO_PLACE);
}

function unitPlay(hand: number, l: number, s: number, targets: Target[] = []): Play {
  return { play: "unit", hand, l, s, targets, choices: [] };
}

test("laneName, placeName, and humanPlaces cover engine labels without touching card names", () => {
  expect(laneName(0)).toBe("L1");
  expect(laneName(2)).toBe("L3");
  expect(placeName(0, 0)).toBe("L1 S1");
  expect(placeName(2, 1)).toBe("L3 S2");

  expect(humanPlaces("A plays Vanilla at L0 S0")).toBe("A plays Vanilla at L1 S1");
  expect(humanPlaces("A plays Vanilla at L0 S0 — A discarded: Koschei")).toBe(
    "A plays Vanilla at L1 S1 — A discarded: Koschei",
  );
  expect(humanPlaces("B plays Vanilla at L1 S0")).toBe("B plays Vanilla at L2 S1");
  expect(humanPlaces("A plays Mouse at L0 S2")).toBe("A plays Mouse at L1 S3");
  expect(humanPlaces("A moves Roo to L0 S1")).toBe("A moves Roo to L1 S2");
  expect(humanPlaces("A moves Roo to L2 S1 — B discarded: Axe Throw")).toBe(
    "A moves Roo to L3 S2 — B discarded: Axe Throw",
  );
  expect(humanPlaces("combat L0 S0")).toBe("combat L1 S1");
  expect(humanPlaces("combat L0 S0: Vanilla (A) hits B's barrier for 1")).toBe(
    "combat L1 S1: Vanilla (A) hits B's barrier for 1",
  );
  expect(humanPlaces("combat L0 S1: Musketeer (A) hits B's L2 barrier for 2")).toBe(
    "combat L1 S2: Musketeer (A) hits B's L3 barrier for 2",
  );
  expect(humanPlaces("combat L1 S0: Vanilla (A), Wolf (B) attack")).toBe(
    "combat L2 S1: Vanilla (A), Wolf (B) attack",
  );
  expect(humanPlaces("combat L0 S0 (Double Attack): Mulan (A) hits Cowardly Lion (B) for 2")).toBe(
    "combat L1 S1 (Double Attack): Mulan (A) hits Cowardly Lion (B) for 2",
  );
  expect(
    humanPlaces(
      "combat L0 S0: Piglet (A) hits Big Bad Wolf (B) for 2; Big Bad Wolf (B) destroys Piglet (A)",
    ),
  ).toBe("combat L1 S1: Piglet (A) hits Big Bad Wolf (B) for 2; Big Bad Wolf (B) destroys Piglet (A)");
  expect(humanPlaces("combat L0 S1 (Double Attack): Mulan (A) hits B's barrier for 2")).toBe(
    "combat L1 S2 (Double Attack): Mulan (A) hits B's barrier for 2",
  );
  expect(humanPlaces("A plays L0 at L0 S2")).toBe("A plays L0 at L1 S3");
  expect(humanPlaces("L0 is a card, not a lane")).toBe("L0 is a card, not a lane");

  const once = humanPlaces("A plays Vanilla at L0 S0");
  expect(humanPlaces(once)).toBe("A plays Vanilla at L2 S2");
});

test("the app never calls humanPlaces twice, and parsers keep engine labels", () => {
  const files = srcFiles();
  const main = files.find((f) => f.name === "main.ts")!.text;
  expect(main).not.toMatch(/humanPlaces\(\s*humanPlaces/);
  expect([...main.matchAll(/\bhumanPlaces\(/g)]).toHaveLength(4);
  expect(main).toContain("label: step.label");
  expect(main).toContain("label: step?.label");
  expect(main).toContain("maskPlayLabel(label, maskOwner)");

  const anim = files.find((f) => f.name === "anim.ts")!.text;
  expect(anim).not.toContain("humanPlaces");
  expect(anim).toContain("parseCombatLunge(label)");

  const history = files.find((f) => f.name === "history.ts")!.text;
  expect(history).not.toContain("humanPlaces");

  const plan = files.find((f) => f.name === "plan.ts")!.text;
  expect(plan).toContain("placeName(");
  expect(plan).not.toContain("humanPlaces");

  const puzzles = files.find((f) => f.name === "puzzles.ts")!.text;
  expect(puzzles).not.toMatch(/L\$\{/);
  const screens = files.find((f) => f.name === "screens.ts")!.text;
  expect(screens).not.toMatch(/\bL\$\{/);
});

test("board tags are L1 L2 L3; plan, reveal, history, and replay agree and never show L0/S0", async ({
  page,
}) => {
  test.setTimeout(120_000);
  await boot(page);
  await page.locator("#modeSelect").selectOption("hotseat");
  await page.locator("#seedInput").fill("2");
  await page.locator("#startBtn").click();
  await keepAll(page);
  await keepAll(page);
  await passIfNeeded(page);

  const tags = (await page.locator("#board .loc-tag").allTextContents()).map((t) => t.trim());
  expect(tags).toEqual(["L1", "L2", "L3"]);
  await page.locator("#board").screenshot({ path: "/opt/cursor/artifacts/human-lanes-board-tags.png" });
  await expect(page.locator("#board [data-l='0']").first()).toBeVisible();
  await expect(page.locator("#board [data-s='0']").first()).toBeVisible();

  const placed = await playFirstLegalUnit(page);
  const at = shown(placed.l, placed.s);
  await expect(page.locator("#planList")).toContainText(`at ${at}`);
  await expect(page.locator("#planList")).toContainText(placed.name);
  await expect(page.locator("#board .lane").nth(placed.l).locator(".loc-tag")).toHaveText(
    laneName(placed.l),
  );
  await assertNoZeroPlaces(page, "#planList");

  await page.locator("#readyBtn").click();
  await passIfNeeded(page);
  await readyEmpty(page);
  await expect(page.locator("#revealBar")).toBeVisible({ timeout: 10_000 });

  await expect(page.locator("#stepList")).toContainText(`at ${at}`);
  await expect(page.locator("#stepList")).toContainText(placed.name);
  await assertNoZeroPlaces(page, "#stepList");
  await assertNoZeroPlaces(page, "#stepLabel");
  await assertNoZeroPlaces(page, "#board");

  const playBtn = page.locator("#stepList button", { hasText: `plays ${placed.name} at ${at}` });
  await expect(playBtn).toBeVisible();
  await page.locator("#planPanel").screenshot({ path: "/opt/cursor/artifacts/human-lanes-reveal-steps.png" });
  await playBtn.click();
  await expect(page.locator("#stepLabel")).toContainText(`plays ${placed.name} at ${at}`);
  await expect(page.locator("#board .lane").nth(placed.l).locator(".loc-tag")).toHaveText(
    laneName(placed.l),
  );

  await skipReveal(page);
  await passIfNeeded(page);
  await expect(page.locator("#historyBtn")).toBeEnabled();
  await page.locator("#historyBtn").click();
  await expect(page.locator("#historyRoundRow")).toBeVisible();
  await assertNoZeroPlaces(page, "#stepList");
  await assertNoZeroPlaces(page, "#stepLabel");
  await expect(page.locator("#stepList")).toContainText(`at ${at}`);
  await page.locator("#historyBackBtn").click();
  await passIfNeeded(page);

  const [download] = await Promise.all([page.waitForEvent("download"), page.locator("#saveGameBtn").click()]);
  const file = await download.path();
  expect(file).toBeTruthy();
  await page.locator("#menuBtn").click();
  await expect(page.locator("#startScreen")).toBeVisible();
  await page.locator("#loadInput").setInputFiles(file!);
  await expect(page.locator("#replayScreen")).toBeVisible();
  await page.locator("#roundScrubber").evaluate((el) => {
    const input = el as HTMLInputElement;
    input.value = "1";
    input.dispatchEvent(new Event("input", { bubbles: true }));
  });
  await page.locator("#replayPlayRoundBtn").click();
  await expect(page.locator("#replayStepList")).toBeVisible();
  await assertNoZeroPlaces(page, "#replayStepList");
  await assertNoZeroPlaces(page, "#replayStepLabel");
  await expect(page.locator("#replayStepList")).toContainText(`at ${at}`);
});

test("a hidden bot play stays nameless and is 1-based", async ({ page }) => {
  test.setTimeout(90_000);
  await boot(page);
  await page.locator("#modeSelect").selectOption("vs-bot");
  await page.locator("#humanSideSelect").selectOption("a");
  await page.locator("#vsBotPolicy").selectOption("eager");
  await expect(page.locator("#showBotHandToggle")).not.toBeChecked();
  await page.locator("#seedInput").fill("5");
  await page.locator("#startBtn").click();
  await keepAll(page);
  await expect(page.locator("#readyBtn")).toBeVisible({ timeout: 15_000 });
  await playFirstLegalUnit(page);
  await expect(page.locator("#botThinking")).toBeHidden({ timeout: 60_000 });
  const bot = await page.evaluate(() => {
    type Play = { play: string; hand?: number; l?: number; s?: number };
    const k = (
      window as unknown as {
        __kestrel: {
          view: (v: number) => { players: { hand: { uid: number | null; name: string }[] | { count: number } }[] };
          plans: () => [Play[], Play[]];
          setPlan: (p: 0 | 1, plan: Play[]) => void;
        };
      }
    ).__kestrel;
    const unit = k.plans()[1]!.find((p) => p.play === "unit");
    if (!unit || unit.l == null || unit.s == null) throw new Error("bot has no unit play");
    k.setPlan(1, [unit]);
    const hand = k.view(-1).players[1]!.hand;
    const card = Array.isArray(hand) ? hand.find((c) => c.uid === unit.hand) : undefined;
    if (!card?.name) throw new Error("bot unit name missing");
    return { name: card.name, at: `L${unit.l + 1} S${unit.s + 1}` };
  });
  await page.locator("#readyBtn").click();
  await expect(page.locator("#revealBar")).toBeVisible({ timeout: 10_000 });
  const list = page.locator("#stepList");
  await expect(list).toContainText(`plays a face-down character at ${bot.at}`);
  await expect(list).not.toContainText(bot.name);
  await assertNoZeroPlaces(page, "#stepList");
  await assertNoZeroPlaces(page, "#stepLabel");
});

test("costly turns cards show Played, Moved, and Cast with the move's start space", async ({ page }) => {
  test.setTimeout(60_000);
  await boot(page);
  await page.locator("#modeSelect").selectOption("vs-bot");
  await page.locator("#seedInput").fill("3");
  await page.locator("#startBtn").click();
  await keepAll(page);
  await passIfNeeded(page);
  await expect(page.locator("#readyBtn")).toBeVisible();

  const built = await page.evaluate(() => {
    const k = (window as unknown as { __kestrel: { catalog: { cards: { id: string; name: string; kind: string }[] } } })
      .__kestrel;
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

  const better: Plan = [
    unitPlay(10, 0, 1),
    { play: "move", unit: 50, l: 1, s: 2 },
    { play: "move", unit: 10, l: 2, s: 0 },
    { play: "spell", hand: 11, targets: [], choices: [] },
    { play: "spell", hand: 11, targets: [{ t: "char", p: 0, l: 2, s: 1 }], choices: [] },
    { play: "spell", hand: 11, targets: [{ t: "barrier", p: 1, l: 0 }], choices: [] },
    { play: "spell", hand: 11, targets: [{ t: "space", l: 2, s: 1 }], choices: [] },
    {
      play: "spell",
      hand: 11,
      targets: [
        { t: "char", p: 0, l: 2, s: 1 },
        { t: "barrier", p: 1, l: 0 },
        { t: "space", l: 2, s: 1 },
      ],
      choices: [],
    },
    unitPlay(10, 0, 1, [{ t: "char", p: 0, l: 2, s: 1 }]),
    { play: "move", unit: 999, l: 2, s: 2 },
  ];
  const finding: CoachFinding = {
    round: 5,
    kind: "misplay",
    played: [unitPlay(10, 0, 1)],
    better,
    snapshot: built.snapshot,
    playedWin: 0.4,
    betterWin: 0.8,
    diff: 0.4,
    se: 0.01,
    samples: 4,
  };
  const report: CoachReport = {
    findings: [finding],
    turns: [{ round: 5, win: 0.4 }],
    checked: 1,
    total: 1,
    done: true,
  };
  await page.evaluate((r) => {
    (window as unknown as { __kestrel: { showCoachReport: (r: CoachReport) => void } }).__kestrel.showCoachReport(r);
  }, report);

  const panel = page.locator("#coachPanel");
  await expect(panel).toBeVisible();
  const betterRow = panel.locator(".coach-plan").filter({ hasText: "Better" });
  const dests = betterRow.locator(".coach-play-dest");
  await expect(dests).toHaveCount(10);
  await expect(dests.nth(0)).toHaveText("Played to L1 S2");
  await expect(dests.nth(1)).toHaveText("Moved from L3 S2 to L2 S3");
  await expect(dests.nth(2)).toHaveText("Moved from L1 S2 to L3 S1");
  await expect(dests.nth(3)).toHaveText("Cast");
  await expect(dests.nth(4)).toHaveText(`Cast on ${built.names.gargoyle}, L3 S2`);
  await expect(dests.nth(5)).toHaveText("Cast on the bot's L1 barrier");
  await expect(dests.nth(6)).toHaveText("Cast at L3 S2");
  await expect(dests.nth(7)).toHaveText(
    `Cast on ${built.names.gargoyle}, L3 S2; on the bot's L1 barrier; at L3 S2`,
  );
  await expect(dests.nth(8)).toHaveText(`Played to L1 S2, on ${built.names.gargoyle}, L3 S2`);
  await expect(dests.nth(9)).toHaveText("Moved to L3 S3");
  await page.locator("#coachPanel").screenshot({ path: "/opt/cursor/artifacts/human-lanes-costly-turns.png" });

  await expect(dests.nth(0).locator(".coach-play-verb")).toHaveClass(/played/);
  await expect(dests.nth(1).locator(".coach-play-verb")).toHaveClass(/moved/);
  await expect(dests.nth(3).locator(".coach-play-verb")).toHaveClass(/cast/);

  const playedColor = await dests.nth(0).locator(".coach-play-verb").evaluate((el) => getComputedStyle(el).color);
  const movedColor = await dests.nth(1).locator(".coach-play-verb").evaluate((el) => getComputedStyle(el).color);
  const castColor = await dests.nth(3).locator(".coach-play-verb").evaluate((el) => getComputedStyle(el).color);
  expect(playedColor).toBe(castColor);
  expect(movedColor).not.toBe(playedColor);

  for (const [w, h] of [
    [1366, 768],
    [1280, 800],
    [800, 1200],
  ] as const) {
    await page.setViewportSize({ width: w, height: h });
    for (let i = 0; i < 10; i++) {
      const box = await dests.nth(i).evaluate((el) => ({
        sw: el.scrollWidth,
        cw: el.clientWidth,
        sh: el.scrollHeight,
        ch: el.clientHeight,
      }));
      expect(box.sw, `dest ${i} width at ${w}x${h}`).toBeLessThanOrEqual(box.cw + 1);
      expect(box.sh, `dest ${i} height at ${w}x${h}`).toBeGreaterThan(0);
    }
  }
});
