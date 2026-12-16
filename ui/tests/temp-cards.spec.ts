import { expect, test, type Page } from "@playwright/test";
import { assertNamesClearOfAlignmentChips, boot, passIfNeeded, skipReveal } from "./helpers.ts";
import { loadSnapshot } from "./stat-seeds.ts";

type TempHandFixture = {
  snapshot: string;
  round: number;
  uids: {
    normal: number;
    temporary: number;
    discardNow: number;
    discardLater: number;
    opponentHidden: number;
  };
};

async function buildTempHandFixture(page: Page): Promise<TempHandFixture> {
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
      };
    };
    g.free();

    const idx = (id: string) => {
      const i = snap.cards.indexOf(id);
      if (i < 0) throw new Error(`card id ${id}`);
      return i;
    };
    const musketeer = idx("musketeer");
    const spell = idx("mind-palace");
    const round = 2;
    snap.state.round = round;
    snap.state.phase = "Plan";
    let uid = snap.state.next_uid;
    const normal = uid++;
    const temporary = uid++;
    const discardNow = uid++;
    const discardLater = uid++;
    const opponentHidden = uid++;
    snap.state.next_uid = uid;

    const pl0 = snap.state.players[0]!;
    pl0.hand = [
      { uid: normal, card: musketeer, cost_delta: 0, temporary: false, discard_before_combat: null },
      { uid: temporary, card: spell, cost_delta: 0, temporary: true, discard_before_combat: null },
      { uid: discardNow, card: spell, cost_delta: 0, temporary: false, discard_before_combat: round },
      { uid: discardLater, card: spell, cost_delta: 0, temporary: false, discard_before_combat: round + 1 },
    ];
    pl0.mana = 10;
    pl0.max_mana = 10;
    const pl1 = snap.state.players[1]!;
    pl1.hand = [
      {
        uid: opponentHidden,
        card: spell,
        cost_delta: 0,
        temporary: true,
        discard_before_combat: round,
      },
    ];
    pl1.mana = 10;
    pl1.max_mana = 10;

    return {
      snapshot: JSON.stringify(snap),
      round,
      uids: { normal, temporary, discardNow, discardLater, opponentHidden },
    };
  });
}

async function cardByUid(page: Page, uid: number) {
  return page.locator(`#bottomHand button.card[data-uid="${uid}"]`);
}

async function tooltipText(page: Page): Promise<string> {
  const tip = page.locator("#cardTip");
  await expect(tip).toBeVisible();
  return (await tip.innerText()).replace(/\s+/g, " ").trim();
}

test.describe("temporary hand cards", () => {
  test.use({ viewport: { width: 1366, height: 768 } });

  test("marks temp copies, tooltips, and hides markers on opponent backs", async ({ page }) => {
    await boot(page);
    const fix = await buildTempHandFixture(page);

    await page.locator("#modeSelect").selectOption("hotseat");
    await loadSnapshot(page, fix.snapshot);

    const normal = await cardByUid(page, fix.uids.normal);
    const temporary = await cardByUid(page, fix.uids.temporary);
    const discardNow = await cardByUid(page, fix.uids.discardNow);
    const discardLater = await cardByUid(page, fix.uids.discardLater);

    await expect(normal).not.toHaveClass(/temp/);
    await expect(normal.locator(".temp-badge")).toHaveCount(0);

    for (const card of [temporary, discardNow, discardLater]) {
      await expect(card).toHaveClass(/temp/);
      await expect(card.locator(".temp-badge")).toHaveText("TEMP");
    }

    await temporary.hover();
    await expect
      .poll(() => tooltipText(page))
      .toMatch(/temporary card/i);
    await expect.poll(() => tooltipText(page)).toContain("Leaves your hand at end of round if not played.");

    await discardNow.hover();
    await expect.poll(() => tooltipText(page)).toContain("Discarded before combat if not played.");

    await discardLater.hover();
    await expect.poll(() => tooltipText(page)).toContain("Discarded before combat next round if not played.");

    await assertNamesClearOfAlignmentChips(page.locator("#bottomHand button.card:not(.back)"));
    await assertTempBadgesClearOfCost(page);
  });

  test("vs-bot opponent backs show no temp markers", async ({ page }) => {
    await boot(page);
    const fix = await buildTempHandFixture(page);
    await page.locator("#modeSelect").selectOption("vs-bot");
    await page.locator("#humanSideSelect").selectOption("a");
    await loadSnapshot(page, fix.snapshot);
    await expect(page.locator("#topHand button.card.back")).toHaveCount(1);
    await expect(page.locator("#topHand .temp-badge")).toHaveCount(0);
    await expect(page.locator("#topHand button.card.temp")).toHaveCount(0);
  });

  test("discard-before-combat card leaves hand when not played", async ({ page }) => {
    await boot(page);
    const fix = await buildTempHandFixture(page);
    await page.locator("#modeSelect").selectOption("hotseat");
    await loadSnapshot(page, fix.snapshot);

    const discardUid = fix.uids.discardNow;
    await expect(await cardByUid(page, discardUid)).toBeVisible();

    await passIfNeeded(page);
    await page.locator("#readyBtn").click();
    await passIfNeeded(page);
    await expect(page.locator("#readyBtn")).toBeVisible({ timeout: 10_000 });
    await page.locator("#readyBtn").click();
    await skipReveal(page);

    const uids = await page.evaluate((uid) => {
      const k = (
        window as unknown as {
          __kestrel: { view: (v: number) => { players: { hand: { uid: number }[] }[] } };
        }
      ).__kestrel;
      const hand = k.view(-1).players[0]!.hand as { uid: number }[];
      return hand.map((c) => c.uid);
    }, discardUid);
    expect(uids).not.toContain(discardUid);
  });
});

type Box = { x: number; y: number; width: number; height: number };

function boxesIntersect(a: Box, b: Box): boolean {
  return a.x < b.x + b.width && a.x + a.width > b.x && a.y < b.y + b.height && a.y + a.height > b.y;
}

async function assertTempBadgesClearOfCost(page: Page): Promise<void> {
  const cards = page.locator("#bottomHand button.card.temp");
  const count = await cards.count();
  for (let i = 0; i < count; i++) {
    const card = cards.nth(i);
    const cost = card.locator(".cost-badge");
    const badge = card.locator(".temp-badge");
    const cb = await cost.boundingBox();
    const bb = await badge.boundingBox();
    expect(cb).toBeTruthy();
    expect(bb).toBeTruthy();
    expect(boxesIntersect(cb!, bb!), `TEMP badge overlaps cost on card ${i}`).toBeFalsy();
  }
}