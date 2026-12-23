import { expect, test, type Page } from "@playwright/test";
import { withRevealStart, REVEAL_START_LABEL } from "../src/history.ts";
import type { CardView, GameView, Plan, ResolveResult, UnitView } from "../src/types.ts";
import {
  boot,
  boxesIntersect,
  keepAll,
  passIfNeeded,
  playFirstLegalUnit,
  readyEmpty,
  skipReveal,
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

const emptyFaceDown = (): boolean[][][] => [
  [
    [false, false, false],
    [false, false, false],
    [false, false, false],
  ],
  [
    [false, false, false],
    [false, false, false],
    [false, false, false],
  ],
];

function blankPlayer(): GameView["players"][0] {
  return {
    mana: 1,
    maxMana: 1,
    destroyed: 0,
    fatigue: 0,
    legendary: "king-arthur",
    hand: [],
    deckCount: 20,
    deck: null,
    graveyard: [],
    barriers: [
      { hp: 5, max: 5, respawned: false, shield: false },
      { hp: 5, max: 5, respawned: false, shield: false },
      { hp: 5, max: 5, respawned: false, shield: false },
    ],
    emblems: [],
    mulliganed: true,
  };
}

function blankUnit(over: Partial<UnitView> = {}): UnitView {
  return {
    uid: 1,
    id: "vanilla",
    name: "Vanilla",
    power: 1,
    health: 1,
    damage: 0,
    remaining: 1,
    traits: {},
    owner: 0,
    movedThisRound: false,
    text: "",
    ...over,
  };
}

function blankView(over: Partial<GameView> = {}): GameView {
  const emptyLane = (): (UnitView | null)[] => [null, null, null];
  const emptySide = (): (UnitView | null)[][] => [emptyLane(), emptyLane(), emptyLane()];
  return {
    round: 1,
    priority: 0,
    phase: "Plan",
    outcome: null,
    viewer: -1,
    players: [blankPlayer(), blankPlayer()],
    board: [emptySide(), emptySide()] as GameView["board"],
    locations: [{ revealed: true }, { revealed: true }, { revealed: true }],
    movesThisGame: [0, 0],
    faceDown: emptyFaceDown(),
    ...over,
  };
}

function cloneView(view: GameView): GameView {
  return JSON.parse(JSON.stringify(view)) as GameView;
}

async function vsBotToReveal(page: Page, seed: string): Promise<void> {
  await page.locator("#modeSelect").selectOption("vs-bot");
  await page.locator("#humanSideSelect").selectOption("a");
  await page.locator("#vsBotPolicy").selectOption("eager");
  await page.locator("#deckASelect").selectOption("three-pigs.json");
  await page.locator("#deckBSelect").selectOption("king-arthur.json");
  await page.locator("#seedInput").fill(seed);
  await page.locator("#startBtn").click();
  await keepAll(page);
  await passIfNeeded(page);
  await expect(page.locator("#readyBtn")).toBeVisible({ timeout: 15_000 });
  await expect(page.locator("#botThinking")).toBeHidden({ timeout: 60_000 });
  await playFirstLegalUnit(page);
  await expect(page.locator("#botThinking")).toBeHidden({ timeout: 60_000 });
  await page.locator("#readyBtn").click();
  await expect(page.locator("#revealBar")).toBeVisible({ timeout: 15_000 });
}

test("withRevealStart drops empty combat and keeps a combat with a real change", () => {
  const start = blankView();
  start.board[0]![0]![0] = blankUnit({ uid: 1, remaining: 1, damage: 0 });

  const fight = cloneView(start);
  const emptyCombat = cloneView(fight);
  const stunOnly = cloneView(fight);
  stunOnly.board[0]![0]![0] = blankUnit({ uid: 1, remaining: 1, damage: 0, traits: { stun: true } });
  const handOnly = cloneView(fight);
  const card: CardView = {
    uid: 2,
    id: "musketeer",
    name: "Musketeer",
    kind: "unit",
    cost: 2,
    power: 2,
    health: 2,
    text: "",
    traits: {},
  };
  handOnly.players[0]!.hand = [card];
  const hpChange = cloneView(fight);
  hpChange.board[0]![0]![0] = blankUnit({ uid: 1, remaining: 0, damage: 1, health: 1 });

  const plans: [Plan, Plan] = [[], []];

  const dropped: ResolveResult = {
    accepted: [0, 0],
    steps: [
      { label: "combat L0 S0: Vanilla (A) hits B's barrier for 1", view: fight },
      { label: "combat", view: emptyCombat },
      { label: "round 2 begins", view: cloneView(fight) },
    ],
  };
  const outDrop = withRevealStart(start, plans, dropped);
  expect(outDrop.steps.map((s) => s.label)).toEqual([
    REVEAL_START_LABEL,
    "combat L0 S0: Vanilla (A) hits B's barrier for 1",
    "round 2 begins",
  ]);

  const stunRes: ResolveResult = {
    accepted: [0, 0],
    steps: [
      { label: "combat L0 S0: Vanilla (A) hits B's barrier for 1", view: fight },
      { label: "combat", view: stunOnly },
    ],
  };
  const outStun = withRevealStart(start, plans, stunRes);
  expect(outStun.steps.filter((s) => s.label === "combat")).toHaveLength(0);
  expect(outStun.steps.some((s) => s.label.startsWith("combat L"))).toBeTruthy();

  const handRes: ResolveResult = {
    accepted: [0, 0],
    steps: [
      { label: "combat L0 S0: Vanilla (A) hits B's barrier for 1", view: fight },
      { label: "combat", view: handOnly },
    ],
  };
  const outHand = withRevealStart(start, plans, handRes);
  expect(outHand.steps.filter((s) => s.label === "combat")).toHaveLength(1);

  const kept: ResolveResult = {
    accepted: [0, 0],
    steps: [
      { label: "combat L0 S0: Vanilla (A) hits B's barrier for 1", view: fight },
      { label: "combat", view: hpChange },
    ],
  };
  const outKept = withRevealStart(start, plans, kept);
  expect(outKept.steps.filter((s) => s.label === "combat")).toHaveLength(1);

  const otherLabel: ResolveResult = {
    accepted: [0, 0],
    steps: [
      { label: "combat L0 S0: Vanilla (A) hits B's barrier for 1", view: fight },
      { label: "combat L0 S1: Vanilla (A) hits B's barrier for 1", view: fight },
    ],
  };
  const outOther = withRevealStart(start, plans, otherLabel);
  expect(outOther.steps.filter((s) => s.label.startsWith("combat L"))).toHaveLength(2);
});

test("vs-bot: surplus Next clicks at the Next centre do not commit the next round", async ({ page }) => {
  test.setTimeout(120_000);
  await boot(page);
  await vsBotToReveal(page, "5");
  const next = page.locator("#revealNext");
  await expect(next).toBeEnabled();
  const n = await page.locator("#stepList button").count();
  expect(n).toBeGreaterThan(0);
  const box = await next.boundingBox();
  expect(box).toBeTruthy();
  const x = box!.x + box!.width / 2;
  const y = box!.y + box!.height / 2;
  for (let i = 0; i < n + 30; i++) {
    await page.mouse.click(x, y);
  }
  await expect(page.locator("#roundNumber")).toHaveText("2");
  await expect(page.locator("#readyBtn")).toBeVisible();
  await expect(page.locator("#planBody")).toBeVisible();
  await expect(page.locator("#revealNext")).toBeDisabled();
});

test("from the last fight step, one Next click reaches planning", async ({ page }) => {
  test.setTimeout(120_000);
  await boot(page);
  await vsBotToReveal(page, "5");
  const buttons = page.locator("#stepList button");
  const labels = await buttons.allTextContents();
  expect(labels.some((t) => /round \d+ begins/.test(t))).toBeFalsy();
  const fightIdx = labels.reduce((acc, t, i) => (t.includes("combat L") ? i : acc), -1);
  expect(fightIdx).toBeGreaterThanOrEqual(0);
  await buttons.nth(fightIdx).click();
  await expect(page.locator("#stepLabel")).toContainText("combat L");
  await page.locator("#revealNext").click();
  await expect(page.locator("#readyBtn")).toBeVisible();
  await expect(page.locator("#roundNumber")).toHaveText("2");
  await expect(page.locator("#planBody")).toBeVisible();
});

test("#board box is stable across planning, reveal, and history at 1366x768", async ({ page }) => {
  test.setTimeout(120_000);
  await page.setViewportSize({ width: 1366, height: 768 });
  await boot(page);
  await page.locator("#modeSelect").selectOption("hotseat");
  await page.locator("#seedInput").fill("2");
  await page.locator("#startBtn").click();
  await keepAll(page);
  await keepAll(page);
  await passIfNeeded(page);
  await readyEmpty(page);
  await readyEmpty(page);
  await skipReveal(page);
  await passIfNeeded(page);
  await expect(page.locator("#readyBtn")).toBeVisible();
  await expect(page.locator("#roundNumber")).toHaveText("2");

  const board = page.locator("#board");
  const next = page.locator("#revealNext");
  const ready = page.locator("#readyBtn");
  const planBoard = await board.boundingBox();
  const planNext = await next.boundingBox();
  const planReady = await ready.boundingBox();
  expect(planBoard).toBeTruthy();
  expect(planNext).toBeTruthy();
  expect(planReady).toBeTruthy();
  expect(boxesIntersect(planNext!, planReady!), "Next intersects Reveal during planning").toBeFalsy();

  await page.locator("#readyBtn").click();
  await passIfNeeded(page);
  await page.locator("#readyBtn").click();
  await expect(page.locator("#revealBar")).toBeVisible({ timeout: 10_000 });
  const revealBoard = await board.boundingBox();
  const revealNext = await next.boundingBox();
  expect(revealBoard).toBeTruthy();
  expect(revealNext).toBeTruthy();
  boxClose(revealBoard!, planBoard!);
  boxClose(revealNext!, planNext!);
  expect(boxesIntersect(revealNext!, planReady!), "Next intersects the reserved Reveal slot").toBeFalsy();

  await page.locator("#historyBtn").click();
  await expect(page.locator("#historyRoundRow")).toBeVisible();
  const histBoard = await board.boundingBox();
  const histNext = await next.boundingBox();
  expect(histBoard).toBeTruthy();
  expect(histNext).toBeTruthy();
  boxClose(histBoard!, planBoard!);
  boxClose(histNext!, planNext!);
  expect(boxesIntersect(histNext!, planReady!), "Next intersects Reveal while in history").toBeFalsy();
});

test("#revealNext keeps its box in planning, reveal, and history and never overlaps #readyBtn", async ({
  page,
}) => {
  test.setTimeout(120_000);
  await page.setViewportSize({ width: 1366, height: 768 });
  await boot(page);
  await page.locator("#modeSelect").selectOption("hotseat");
  await page.locator("#seedInput").fill("2");
  await page.locator("#startBtn").click();
  await keepAll(page);
  await keepAll(page);
  await passIfNeeded(page);
  await expect(page.locator("#readyBtn")).toBeVisible();
  const next = page.locator("#revealNext");
  const ready = page.locator("#readyBtn");
  await expect(next).toBeVisible();
  await expect(next).toBeDisabled();
  const planNext = await next.boundingBox();
  const planReady = await ready.boundingBox();
  expect(planNext).toBeTruthy();
  expect(planReady).toBeTruthy();
  expect(boxesIntersect(planNext!, planReady!)).toBeFalsy();

  await readyEmpty(page);
  await readyEmpty(page);
  await expect(page.locator("#revealBar")).toBeVisible({ timeout: 10_000 });
  await expect(next).toBeEnabled();
  const revealNext = await next.boundingBox();
  expect(revealNext).toBeTruthy();
  boxClose(revealNext!, planNext!);
  expect(boxesIntersect(revealNext!, planReady!)).toBeFalsy();

  await page.locator("#historyBtn").click();
  await expect(page.locator("#historyBackBtn")).toBeVisible();
  const histNext = await next.boundingBox();
  expect(histNext).toBeTruthy();
  boxClose(histNext!, planNext!);
  expect(boxesIntersect(histNext!, planReady!)).toBeFalsy();
});

test("Back from planning opens the last round; Next returns with the plan intact", async ({ page }) => {
  test.setTimeout(120_000);
  await boot(page);
  await vsBotToReveal(page, "5");
  await page.locator("#revealSkip").click();
  await passIfNeeded(page);
  await expect(page.locator("#readyBtn")).toBeVisible({ timeout: 15_000 });
  await playFirstLegalUnit(page);
  const pending = (await page.locator("#planList").textContent()) ?? "";
  expect(pending).not.toMatch(/Plan is empty/);
  const back = page.locator("#revealPrev");
  await expect(back).toBeEnabled();
  await back.click();
  await expect(page.locator("#historyRoundRow")).toBeVisible();
  await page.locator("#stepList button").last().click();
  await page.locator("#revealNext").click();
  await expect(page.locator("#readyBtn")).toBeVisible();
  await expect(page.locator("#planList")).toHaveText(pending);
});

test("Auto toggles to Pause and stops", async ({ page }) => {
  test.setTimeout(60_000);
  await boot(page);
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
  const auto = page.locator("#revealAuto");
  await expect(auto).toHaveText("Auto");
  await page.locator("#revealNext").click();
  await auto.click();
  await expect(auto).toHaveText("Pause");
  await auto.click();
  await expect(auto).toHaveText("Auto");
  await expect(page.locator("#revealBar")).toBeVisible();
  await auto.click();
  await expect(auto).toHaveText("Pause");
  await page.locator("#revealPrev").click();
  await expect(auto).toHaveText("Auto");
  await expect(page.locator("#revealBar")).toBeVisible();
});

test("game end by Next reaches the outcome screen", async ({ page }) => {
  test.setTimeout(180_000);
  await boot(page);
  await page.locator("#modeSelect").selectOption("vs-bot");
  await page.locator("#humanSideSelect").selectOption("a");
  await page.locator("#vsBotPolicy").selectOption("eager");
  await page.locator("#deckASelect").selectOption("king-arthur.json");
  await page.locator("#deckBSelect").selectOption("three-pigs.json");
  await page.locator("#seedInput").fill("3");
  await page.locator("#startBtn").click();

  for (let i = 0; i < 40; i++) {
    if (await page.locator("#outcomeScreen").isVisible()) break;
    if (await page.locator("#keepAllBtn").isVisible()) {
      await page.locator("#keepAllBtn").click();
      await passIfNeeded(page);
      continue;
    }
    const skip = page.locator("#revealSkip");
    if (await skip.isEnabled()) {
      const phase = await page.evaluate(() => {
        const k = (window as unknown as { __kestrel: { view: (v: number) => { phase: string } } }).__kestrel;
        return k.view(-1).phase;
      });
      if (phase === "Over") break;
      await skip.click();
      await passIfNeeded(page);
      continue;
    }
    if (await page.locator("#readyBtn").isVisible()) {
      await readyEmpty(page);
      await expect(page.locator("#botThinking")).toBeHidden({ timeout: 60_000 });
      continue;
    }
    await page.waitForTimeout(100);
  }

  await expect(page.locator("#outcomeScreen")).toBeHidden();
  await expect(page.locator("#revealBar")).toBeVisible({ timeout: 15_000 });
  const next = page.locator("#revealNext");
  for (let i = 0; i < 80; i++) {
    if (await page.locator("#outcomeScreen").isVisible()) break;
    if (!(await next.isEnabled())) break;
    await next.click();
  }
  await expect(page.locator("#outcomeScreen")).toBeVisible({ timeout: 15_000 });
});

test("ArrowRight in planning does nothing", async ({ page }) => {
  test.setTimeout(60_000);
  await boot(page);
  await page.locator("#modeSelect").selectOption("hotseat");
  await page.locator("#seedInput").fill("2");
  await page.locator("#startBtn").click();
  await keepAll(page);
  await keepAll(page);
  await passIfNeeded(page);
  await expect(page.locator("#readyBtn")).toBeVisible();
  await expect(page.locator("#roundNumber")).toHaveText("1");
  await page.keyboard.press("ArrowRight");
  await expect(page.locator("#readyBtn")).toBeVisible();
  await expect(page.locator("#roundNumber")).toHaveText("1");
  await expect(page.locator("#revealBar")).toBeHidden();
});

test("at 1024x768 Back label stays on one line without clipping", async ({ page }) => {
  await page.setViewportSize({ width: 1024, height: 768 });
  await boot(page);
  await page.locator("#modeSelect").selectOption("hotseat");
  await page.locator("#seedInput").fill("2");
  await page.locator("#startBtn").click();
  await keepAll(page);
  await keepAll(page);
  await passIfNeeded(page);
  await expect(page.locator("#readyBtn")).toBeVisible();
  const prev = page.locator("#revealPrev");
  await expect(prev).toBeVisible();
  const metrics = await prev.evaluate((el: HTMLElement) => {
    let lines = 0;
    const walker = document.createTreeWalker(el, NodeFilter.SHOW_TEXT);
    let node: Node | null;
    while ((node = walker.nextNode())) {
      if (!node.textContent?.trim()) continue;
      const range = document.createRange();
      range.selectNodeContents(node);
      lines = Math.max(lines, range.getClientRects().length);
    }
    return { scrollWidth: el.scrollWidth, clientWidth: el.clientWidth, lines };
  });
  expect(metrics.scrollWidth).toBeLessThanOrEqual(metrics.clientWidth);
  expect(metrics.lines).toBe(1);
});

test("Back from planning scrolls the current step into the step list", async ({ page }) => {
  test.setTimeout(120_000);
  await page.setViewportSize({ width: 1024, height: 600 });
  await boot(page);
  await vsBotToReveal(page, "5");
  await skipReveal(page);
  await passIfNeeded(page);
  await expect(page.locator("#readyBtn")).toBeVisible({ timeout: 15_000 });
  await page.locator("#revealPrev").click();
  await expect(page.locator("#historyRoundRow")).toBeVisible();
  const list = page.locator("#stepList");
  await expect.poll(async () => list.evaluate((el) => el.scrollHeight > el.clientHeight)).toBe(true);
  const current = list.locator("button.current");
  await expect(current).toBeVisible();
  const listBox = await list.boundingBox();
  const curBox = await current.boundingBox();
  expect(listBox).toBeTruthy();
  expect(curBox).toBeTruthy();
  expect(curBox!.y).toBeGreaterThanOrEqual(listBox!.y - 1);
  expect(curBox!.y + curBox!.height).toBeLessThanOrEqual(listBox!.y + listBox!.height + 1);
});

test("Skip from step 1 leaves no board animation fx", async ({ page }) => {
  test.setTimeout(60_000);
  await boot(page);
  await vsBotToReveal(page, "5");
  await expect(page.locator("#animToggleLive")).toBeChecked();
  await expect(page.locator("#stepCounter")).toHaveText(/^1 \//);
  await page.locator("#revealSkip").click();
  await expect(page.locator("#readyBtn")).toBeVisible({ timeout: 15_000 });
  await page.waitForTimeout(50);
  expect(await page.locator(".anim-fx").count()).toBe(0);
});
