import { expect, test } from "@playwright/test";
import { boot } from "./helpers.ts";
import { loadSnapshot } from "./stat-seeds.ts";

async function planningSnapshotWithExtraMana(
  page: import("@playwright/test").Page,
): Promise<{ snapshot: string; mana: number; maxMana: number }> {
  return page.evaluate(() => {
    const k = window.__kestrel!;
    const cat = k.catalog;
    const Game = k.Game;
    const deckJson = (d: (typeof cat.decks)[0]) =>
      JSON.stringify({ name: d.name, legendary: d.legendary, cards: d.cards });
    const da = deckJson(cat.decks[0]!);
    const db = deckJson(cat.decks[1] ?? cat.decks[0]!);
    const seedNum = 2;
    const g = new Game(String(seedNum), da, db);
    for (let p = 0; p < 2; p++) {
      try {
        g.mulligan(p, g.botMulligan("eager", p, seedNum + p));
      } catch {
        g.mulligan(p, 0);
      }
    }
    const view = JSON.parse(g.view(-1)) as { phase: string };
    if (view.phase !== "Plan") {
      g.free();
      throw new Error(`expected Plan after mulligan, got ${view.phase}`);
    }
    const snap = JSON.parse(g.snapshot()) as {
      state: { players: { mana: number; max_mana: number }[]; phase: string };
    };
    const pl = snap.state.players[0]!;
    const carry = 2;
    pl.mana = pl.max_mana + carry;
    snap.state.phase = "Plan";
    g.free();
    return { snapshot: JSON.stringify(snap), mana: pl.mana, maxMana: pl.max_mana };
  });
}

test("mana display uses maxMana as denominator when mana exceeds max", async ({ page }) => {
  await boot(page);
  const { snapshot, mana, maxMana } = await planningSnapshotWithExtraMana(page);
  expect(mana).toBeGreaterThan(maxMana);

  await loadSnapshot(page, snapshot);
  const expected = `${mana}/${maxMana}`;
  await expect(page.locator("#planMana")).toHaveText(expected);
  await expect(page.locator("#manaLeft")).toHaveText(expected);

  const units = page.locator("#bottomHand button.card[data-kind='unit']:not([disabled])");
  const n = await units.count();
  expect(n).toBeGreaterThan(0);
  let cost = 0;
  let placed = false;
  for (let i = 0; i < n; i++) {
    const card = units.nth(i);
    await card.click();
    const spots = page.locator("#board .space.highlight");
    if ((await spots.count()) === 0) continue;
    cost = Number((await card.locator(".cost-badge").textContent()) ?? "0");
    expect(cost).toBeGreaterThan(0);
    expect(cost).toBeLessThanOrEqual(mana);
    await spots.first().click();
    const choices = page.locator("#choiceRow button");
    if (await choices.count()) await choices.first().click();
    placed = true;
    break;
  }
  expect(placed).toBeTruthy();

  const after = `${mana - cost}/${maxMana}`;
  await expect(page.locator("#planMana")).toHaveText(after);
  await expect(page.locator("#manaLeft")).toHaveText(after);
});