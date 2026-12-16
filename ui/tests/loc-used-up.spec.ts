import { expect, test, type Page } from "@playwright/test";
import { boot } from "./helpers.ts";
import { loadSnapshot } from "./stat-seeds.ts";

type LocSpec = { id: string; firstOnly: number; ruined?: boolean };

async function locSnapshot(page: Page, locs: [LocSpec, LocSpec, LocSpec]): Promise<string> {
  return page.evaluate((specs) => {
    const k = window.__kestrel!;
    const cat = k.catalog;
    const Game = k.Game;
    const deckJson = (d: (typeof cat.decks)[0]) =>
      JSON.stringify({ name: d.name, legendary: d.legendary, cards: d.cards });
    const da = deckJson(cat.decks[0]!);
    const db = deckJson(cat.decks[1] ?? cat.decks[0]!);
    const g = new Game("1", da, db);
    for (let p = 0; p < 2; p++) {
      try {
        g.mulligan(p, 0);
      } catch {
        /* already mulliganed */
      }
    }
    const snap = JSON.parse(g.snapshot()) as {
      locations: string[];
      state: {
        round: number;
        phase: string;
        loc_first_only: number[];
        locations: { id: number; revealed: boolean; ruined: boolean }[];
      };
    };
    g.free();

    snap.state.round = 3;
    snap.state.phase = "Plan";
    snap.state.loc_first_only = specs.map((s) => s.firstOnly);
    for (let i = 0; i < 3; i++) {
      const spec = specs[i]!;
      const idx = snap.locations.indexOf(spec.id);
      if (idx < 0) throw new Error(`unknown location ${spec.id}`);
      snap.state.locations[i]!.id = idx;
      snap.state.locations[i]!.revealed = true;
      snap.state.locations[i]!.ruined = Boolean(spec.ruined);
    }
    return JSON.stringify(snap);
  }, locs);
}

function locCard(page: Page, l: number) {
  return page.locator("#board .lane").nth(l).locator(".loc-card");
}

test("used-up global firstOnly, fresh location, and per-player Used by tag", async ({ page }) => {
  await boot(page);
  const snapshot = await locSnapshot(page, [
    { id: "loc-overloaded-circuit", firstOnly: 0x80 },
    { id: "loc-overloaded-circuit", firstOnly: 0 },
    { id: "loc-wall-of-dumpty", firstOnly: 1 },
  ]);
  await loadSnapshot(page, snapshot);

  const view = await page.evaluate(() => window.__kestrel!.view(-1));
  expect(view.locations[0]).toMatchObject({
    id: "loc-overloaded-circuit",
    usedUp: true,
    usedBy: [false, false],
    ruined: false,
  });
  expect(view.locations[1]).toMatchObject({
    id: "loc-overloaded-circuit",
    usedUp: false,
    usedBy: [false, false],
  });
  expect(view.locations[2]).toMatchObject({
    id: "loc-wall-of-dumpty",
    usedUp: false,
    usedBy: [true, false],
  });

  const fired = locCard(page, 0);
  await expect(fired).toHaveClass(/used-up/);
  await expect(fired.locator(".loc-used-tag")).toHaveText("Used");
  await expect(fired).toHaveAttribute("title", "One-time effect already happened");
  await expect(fired.locator(".card-name")).toContainText("Overloaded Circuit");

  const fresh = locCard(page, 1);
  await expect(fresh).not.toHaveClass(/used-up/);
  await expect(fresh.locator(".loc-used-tag")).toHaveCount(0);
  await expect(fresh.locator(".card-name")).toContainText("Overloaded Circuit");

  const partial = locCard(page, 2);
  await expect(partial).not.toHaveClass(/used-up/);
  await expect(partial.locator(".loc-used-tag.owner-a")).toHaveText("Used by A");
  await expect(partial.locator(".card-name")).toContainText("Wall of Dumpty");

  await page.locator("#board").screenshot({ path: "/opt/cursor/artifacts/loc-used-up-board.png" });
});

test("ruined location shows Ruined tag", async ({ page }) => {
  await boot(page);
  const snapshot = await locSnapshot(page, [
    { id: "loc-the-well", firstOnly: 0, ruined: true },
    { id: "loc-wall-of-dumpty", firstOnly: 2 },
    { id: "loc-foot-race", firstOnly: 0x80 | 0b11 },
  ]);
  await loadSnapshot(page, snapshot);

  const ruined = locCard(page, 0);
  await expect(ruined).toHaveClass(/used-up/);
  await expect(ruined.locator(".loc-used-tag")).toHaveText("Ruined");
  await expect(ruined).toHaveAttribute("title", "Ruined");

  const usedByB = locCard(page, 1);
  await expect(usedByB).not.toHaveClass(/used-up/);
  await expect(usedByB.locator(".loc-used-tag.owner-b")).toHaveText("Used by B");

  const ongoing = locCard(page, 2);
  await expect(ongoing).not.toHaveClass(/used-up/);
  await expect(ongoing.locator(".loc-used-tag")).toHaveCount(0);

  await page.locator("#board").screenshot({ path: "/opt/cursor/artifacts/loc-ruined-board.png" });
});
