import { expect, test, type Page } from "@playwright/test";
import { parseCombatLunge } from "../src/anim.ts";
import {
  boot,
  keepAll,
  passIfNeeded,
  playFirstLegalUnit,
  readyEmpty,
} from "./helpers.ts";
import { loadSnapshot } from "./stat-seeds.ts";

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
  expect(parseCombatLunge("combat L0 S1 (Double Attack): Mulan (A) hits B's barrier for 2")).toEqual({
    l: 0,
    s: 1,
    attackers: [0],
    target: { kind: "barrier", p: 1, l: 0 },
  });
  expect(
    parseCombatLunge("combat L0 S0 (Double Attack): Mulan (A) hits Cowardly Lion (B) for 2"),
  ).toEqual({
    l: 0,
    s: 0,
    attackers: [0],
    target: { kind: "unit", p: 1 },
  });
  expect(parseCombatLunge("combat L0 S0")).toBeNull();
  expect(parseCombatLunge("combat L0 S0 (Double Attack)")).toBeNull();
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

async function buildDoubleAttackSnapshot(page: Page): Promise<string> {
  return page.evaluate(() => {
    const k = window.__kestrel!;
    const cat = k.catalog;
    const Game = k.Game;
    const deckJson = (d: (typeof cat.decks)[0]) =>
      JSON.stringify({ name: d.name, legendary: d.legendary, cards: d.cards });
    const da = deckJson(cat.decks[0]!);
    const db = deckJson(cat.decks[1] ?? cat.decks[0]!);
    const g = new Game("4", da, db);
    for (let p = 0; p < 2; p++) {
      try {
        g.mulligan(p, g.botMulligan("eager", p, 4 + p));
      } catch {
        g.mulligan(p, 0);
      }
    }
    const snap = JSON.parse(g.snapshot()) as {
      cards: string[];
      locations: string[];
      state: {
        round: number;
        phase: string;
        priority: number;
        next_uid: number;
        board: unknown[][][];
        locations: { id: number; revealed: boolean; ruined: boolean }[];
        players: { hand: unknown[]; mana: number; max_mana: number }[];
      };
    };
    g.free();

    const emptyTraits = {
      firstStrike: false,
      doubleAttack: false,
      trample: false,
      deathtouch: false,
      defender: false,
      shield: false,
      rebirth: false,
      movable: false,
      stun: false,
      temporary: false,
    };
    const idx = (id: string) => {
      const i = snap.cards.indexOf(id);
      if (i < 0) throw new Error(`card id ${id}`);
      return i;
    };
    const def = (id: string) => {
      const c = cat.cards.find((x) => x.id === id);
      if (!c) throw new Error(`catalog ${id}`);
      return c;
    };
    const makeUnit = (uid: number, id: string, owner: number) => {
      const c = def(id);
      return {
        uid,
        card: idx(id),
        owner,
        power: c.power,
        health: c.health,
        damage: 0,
        traits: { ...emptyTraits, ...c.traits },
        moved_this_round: false,
      };
    };
    const emptyLane = () => [null, null, null];
    const well = snap.locations.indexOf("loc-the-well");
    if (well < 0) throw new Error("loc-the-well");
    snap.state.round = 1;
    snap.state.phase = "Plan";
    snap.state.priority = 0;
    let uid = snap.state.next_uid;
    const mulan = makeUnit(uid++, "mulan", 0);
    const lion = makeUnit(uid++, "cowardly-lion", 1);
    snap.state.next_uid = uid;
    snap.state.board = [
      [[mulan, null, null], emptyLane(), emptyLane()],
      [[lion, null, null], emptyLane(), emptyLane()],
    ];
    snap.state.locations = [
      { id: well, revealed: true, ruined: false },
      { id: well, revealed: true, ruined: false },
      { id: well, revealed: true, ruined: false },
    ];
    snap.state.players[0]!.hand = [];
    snap.state.players[1]!.hand = [];
    snap.state.players[0]!.mana = 10;
    snap.state.players[0]!.max_mana = 10;
    snap.state.players[1]!.mana = 10;
    snap.state.players[1]!.max_mana = 10;
    return JSON.stringify(snap);
  });
}

async function spaceHasRunningAnim(page: Page, p: number, l: number, s: number): Promise<boolean> {
  return page.evaluate(
    ({ p, l, s }) => {
      const el = document.querySelector(`[data-act="space"][data-p="${p}"][data-l="${l}"][data-s="${s}"]`);
      if (!(el instanceof HTMLElement)) return false;
      return el.getAnimations().some((a) => a.playState === "running" || a.playState === "pending");
    },
    { p, l, s },
  );
}

test("Double Attack vs a unit plays two lunges and lists both combat steps", async ({ page }) => {
  await boot(page);
  await page.locator("#modeSelect").selectOption("hotseat");
  const snapshot = await buildDoubleAttackSnapshot(page);
  await loadSnapshot(page, snapshot);
  await passIfNeeded(page);
  await expect(page.locator("#readyBtn")).toBeVisible();
  await expect(page.locator("#animToggleLive")).toBeChecked();
  await readyEmpty(page);
  await readyEmpty(page);
  await expect(page.locator("#revealBar")).toBeVisible({ timeout: 10_000 });

  const labels = await page.locator("#stepList button").allTextContents();
  const combat = labels.filter((t) => t.includes("combat L0 S0"));
  expect(combat).toHaveLength(2);
  expect(combat[0]).toContain("combat L0 S0: Mulan (A) hits Cowardly Lion (B) for 2");
  expect(combat[0]).not.toContain("(Double Attack)");
  expect(combat[1]).toContain("combat L0 S0 (Double Attack): Mulan (A) hits Cowardly Lion (B) for 2");
  await expect(page.locator("#stepList")).toContainText("(Double Attack)");

  const firstIdx = labels.findIndex((t) => t.includes("combat L0 S0:") && !t.includes("(Double Attack)"));
  const secondIdx = labels.findIndex((t) => t.includes("combat L0 S0 (Double Attack)"));
  expect(firstIdx).toBeGreaterThanOrEqual(0);
  expect(secondIdx).toBe(firstIdx + 1);

  await page.locator("#stepList button").nth(firstIdx).click();
  await expect.poll(() => spaceHasRunningAnim(page, 0, 0, 0)).toBeTruthy();

  await page.locator("#stepList button").nth(secondIdx).click();
  await expect.poll(() => spaceHasRunningAnim(page, 0, 0, 0)).toBeTruthy();
});
