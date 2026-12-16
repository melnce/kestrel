import { expect, test, type Locator, type Page } from "@playwright/test";
import { promises as fs } from "node:fs";
import { boot } from "./helpers.ts";
import { loadSnapshot } from "./stat-seeds.ts";

async function buildVaultBridesSnapshot(page: Page): Promise<string> {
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
        board: unknown[][][];
        locations: { id: number; revealed: boolean; ruined?: boolean }[];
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
    const locIdx = (id: string) => {
      const i = snap.locations.indexOf(id);
      if (i < 0) throw new Error(`loc id ${id}`);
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

    snap.state.round = 1;
    snap.state.phase = "Plan";
    let uid = snap.state.next_uid;
    const vaultBrides = makeUnit(uid++, "brides-of-dracula", 0);
    const otherBrides = makeUnit(uid++, "brides-of-dracula", 0);
    snap.state.next_uid = uid;
    snap.state.board = [
      [
        [vaultBrides, null, null],
        [otherBrides, null, null],
        [null, null, null],
      ],
      [
        [null, null, null],
        [null, null, null],
        [null, null, null],
      ],
    ];
    snap.state.locations[0]!.id = locIdx("loc-anti-magic-vault");
    snap.state.locations[0]!.revealed = true;
    snap.state.locations[1]!.id = locIdx("loc-the-well");
    snap.state.locations[1]!.revealed = true;
    return JSON.stringify(snap);
  });
}

function bridesAt(page: Page, l: number): Locator {
  return page.locator(`#board .space.unit[data-card-id="brides-of-dracula"][data-l="${l}"]`);
}

test("Anti-Magic Vault hides ability icons and notes abilities removed", async ({ page }) => {
  await boot(page);
  await page.locator("#modeSelect").selectOption("hotseat");
  const snapshot = await buildVaultBridesSnapshot(page);
  await loadSnapshot(page, snapshot);

  const vault = bridesAt(page, 0);
  const other = bridesAt(page, 1);
  await expect(vault).toBeVisible();
  await expect(other).toBeVisible();

  await expect(vault.locator(".kw-slot-bc")).toHaveCount(0);
  await expect(vault.locator(".kw-icon.kw-ongoing")).toHaveCount(0);
  await expect(other.locator(".kw-icon.kw-ongoing")).toHaveCount(1);

  const god = await page.evaluate(() => {
    const view = window.__kestrel!.view(-1);
    const a = view.board[0]![0]![0];
    const b = view.board[0]![1]![0];
    return { vault: a?.silenced, other: b?.silenced, vaultName: a?.name, otherName: b?.name };
  });
  expect(god.vault).toBe(true);
  expect(god.other).toBe(false);

  await fs.mkdir("/opt/cursor/artifacts", { recursive: true });
  await page.screenshot({ path: "/opt/cursor/artifacts/vault-silenced-board.png", fullPage: false });

  await vault.hover();
  const tip = page.locator("#cardTip");
  await expect(tip).toBeVisible();
  await expect(tip).toContainText("Abilities removed");
  await expect(tip.locator(".tip-text.silenced")).toBeVisible();
  await expect(tip.locator(".tip-abilities-removed")).toHaveText("Abilities removed");
  await page.screenshot({ path: "/opt/cursor/artifacts/vault-silenced-tooltip.png" });

  await other.hover();
  await expect(tip).toBeVisible();
  await expect(tip).not.toContainText("Abilities removed");
  await expect(tip.locator(".tip-text.silenced")).toHaveCount(0);
  await page.screenshot({ path: "/opt/cursor/artifacts/vault-other-brides-tooltip.png" });
});
