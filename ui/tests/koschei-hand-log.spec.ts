import { expect, test, type Page } from "@playwright/test";
import { boot, passIfNeeded, skipReveal } from "./helpers.ts";
import { loadSnapshot } from "./stat-seeds.ts";

type GenieKoscheiFixture = {
  snapshot: string;
  uids: { koschei: number; axe: number; genie: number };
};

async function buildGenieKoscheiFixture(page: Page): Promise<GenieKoscheiFixture> {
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
        next_uid: number;
        players: {
          hand: {
            uid: number;
            card: number;
            cost_delta: number;
            temporary: boolean;
            discard_before_combat: number | null;
            muted: boolean;
          }[];
          mana: number;
          max_mana: number;
        }[];
        board: unknown;
        locations: { id: number; revealed: boolean; ruined: boolean }[];
        hand_deltas: [number, number, number][];
      };
    };
    g.free();

    const idx = (id: string) => {
      const i = snap.cards.indexOf(id);
      if (i < 0) throw new Error(`card id ${id}`);
      return i;
    };
    const koscheiCard = idx("koschei");
    const axeCard = idx("axe-throw");
    const genieCard = idx("genie");
    const well = snap.locations.indexOf("loc-the-well");
    if (well < 0) throw new Error("loc-the-well");
    snap.state.round = 2;
    snap.state.phase = "Plan";
    let uid = snap.state.next_uid;
    const koschei = uid++;
    const axe = uid++;
    const genie = uid++;
    snap.state.next_uid = uid;

    const pl0 = snap.state.players[0]!;
    pl0.hand = [
      { uid: koschei, card: koscheiCard, cost_delta: 0, temporary: false, discard_before_combat: null, muted: false },
      { uid: axe, card: axeCard, cost_delta: 0, temporary: false, discard_before_combat: null, muted: false },
      { uid: genie, card: genieCard, cost_delta: 0, temporary: false, discard_before_combat: null, muted: false },
    ];
    pl0.mana = 10;
    pl0.max_mana = 10;
    const pl1 = snap.state.players[1]!;
    pl1.hand = [];
    pl1.mana = 10;
    pl1.max_mana = 10;
    const emptyLane = () => [null, null, null];
    snap.state.board = [
      [emptyLane(), emptyLane(), emptyLane()],
      [emptyLane(), emptyLane(), emptyLane()],
    ];
    // Seed 4's locations changed when the pool grew to 71; pin The Well so a
    // reveal-discard location cannot stack a second Koschei +2/+2.
    snap.state.locations = [
      { id: well, revealed: true, ruined: false },
      { id: well, revealed: true, ruined: false },
      { id: well, revealed: true, ruined: false },
    ];
    snap.state.hand_deltas = [];

    return { snapshot: JSON.stringify(snap), uids: { koschei, axe, genie } };
  });
}

test.describe("Koschei hand buff and discard log", () => {
  test.use({ viewport: { width: 1366, height: 768 } });

  test("Genie discard names cards and Koschei shows 5/5 in hand", async ({ page }) => {
    await boot(page);
    const fix = await buildGenieKoscheiFixture(page);
    await page.locator("#modeSelect").selectOption("vs-bot");
    await page.locator("#humanSideSelect").selectOption("a");
    await page.locator("#vsBotPolicy").selectOption("eager");
    await loadSnapshot(page, fix.snapshot);
    await passIfNeeded(page);

    const genie = page.locator(`#bottomHand button.card[data-uid="${fix.uids.genie}"]`);
    await expect(genie).toBeVisible();
    await genie.click();
    const spot = page.locator("#board .space.highlight").first();
    await expect(spot).toBeVisible();
    await spot.click();
    await page.locator("#readyBtn").click();

    await expect(page.locator("#revealBar")).toBeVisible({ timeout: 15_000 });
    const stepList = page.locator("#stepList");
    await expect(stepList).toContainText("A discarded: Koschei, Axe Throw");
    await expect(stepList).toContainText("Koschei returned to A's hand +2/+2");

    const genieStep = page.locator("#stepList button", { hasText: "A plays Genie" });
    await expect(genieStep).toBeVisible();
    const box = await genieStep.boundingBox();
    expect(box, "Genie step label is on screen at 1366×768").toBeTruthy();
    expect(box!.width).toBeLessThanOrEqual(1366);
    expect(box!.height).toBeGreaterThan(0);
    expect(box!.height).toBeLessThan(120);
    await genieStep.click();

    const koschei = page.locator(`#bottomHand button.card[data-card-id="koschei"]`);
    await expect(koschei).toBeVisible();
    const pow = koschei.locator(".stats .pow");
    const hp = koschei.locator(".stats .hp");
    await expect(pow).toHaveClass(/stat-buffed/);
    await expect(hp).toHaveClass(/stat-buffed/);
    await expect(pow).toContainText("5");
    await expect(hp).toContainText("5");
    await expect(pow.locator(".stat-marker")).toHaveText("▲");
    await expect(hp.locator(".stat-marker")).toHaveText("▲");

    await koschei.hover();
    const tip = page.locator("#cardTip");
    await expect(tip).toBeVisible();
    await expect.poll(async () => (await tip.innerText()).replace(/\s+/g, " ")).toContain(
      "Attack 5 (base 3, +2)",
    );

    await skipReveal(page);
    await passIfNeeded(page);
    await expect(page.locator("#readyBtn")).toBeVisible({ timeout: 15_000 });
    await expect(koschei).toBeVisible();
    await expect(koschei.locator(".stats .pow")).toHaveClass(/stat-buffed/);
    await expect(koschei.locator(".stats .hp")).toHaveClass(/stat-buffed/);

    await page.locator("#historyBtn").click();
    await expect(page.locator("#historyRoundRow")).toBeVisible();
    await expect(page.locator("#stepList")).toContainText("A discarded: Koschei, Axe Throw");
    await expect(page.locator("#stepList")).toContainText("Koschei returned to A's hand +2/+2");
  });

  test("stacked hand deltas show 7/7 and tooltip +4", async ({ page }) => {
    await boot(page);
    const fix = await page.evaluate(() => {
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
        state: {
          round: number;
          phase: string;
          next_uid: number;
          players: {
            hand: {
              uid: number;
              card: number;
              cost_delta: number;
              temporary: boolean;
              discard_before_combat: number | null;
            }[];
            mana: number;
            max_mana: number;
          }[];
          board: unknown;
          hand_deltas: [number, number, number][];
        };
      };
      g.free();
      const idx = (id: string) => {
        const i = snap.cards.indexOf(id);
        if (i < 0) throw new Error(`card id ${id}`);
        return i;
      };
      let uid = snap.state.next_uid;
      const koschei = uid++;
      snap.state.next_uid = uid;
      snap.state.round = 2;
      snap.state.phase = "Plan";
      const pl0 = snap.state.players[0]!;
      pl0.hand = [
        { uid: koschei, card: idx("koschei"), cost_delta: 0, temporary: false, discard_before_combat: null },
      ];
      pl0.mana = 10;
      pl0.max_mana = 10;
      snap.state.players[1]!.hand = [];
      snap.state.hand_deltas = [[koschei, 4, 4]];
      const emptyLane = () => [null, null, null];
      snap.state.board = [
        [emptyLane(), emptyLane(), emptyLane()],
        [emptyLane(), emptyLane(), emptyLane()],
      ];
      return { snapshot: JSON.stringify(snap), uid: koschei };
    });

    await page.locator("#modeSelect").selectOption("vs-bot");
    await page.locator("#humanSideSelect").selectOption("a");
    await page.locator("#vsBotPolicy").selectOption("eager");
    await loadSnapshot(page, fix.snapshot);
    await passIfNeeded(page);

    const koschei = page.locator(`#bottomHand button.card[data-uid="${fix.uid}"]`);
    await expect(koschei).toBeVisible();
    const pow = koschei.locator(".stats .pow");
    const hp = koschei.locator(".stats .hp");
    await expect(pow).toHaveClass(/stat-buffed/);
    await expect(hp).toHaveClass(/stat-buffed/);
    await expect(pow).toContainText("7");
    await expect(hp).toContainText("7");
    await expect(pow.locator(".stat-marker")).toHaveText("▲");
    await expect(hp.locator(".stat-marker")).toHaveText("▲");

    await koschei.hover();
    const tip = page.locator("#cardTip");
    await expect(tip).toBeVisible();
    await expect.poll(async () => (await tip.innerText()).replace(/\s+/g, " ")).toContain(
      "Attack 7 (base 3, +4)",
    );
  });
});
