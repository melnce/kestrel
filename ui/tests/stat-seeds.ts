import { expect, type Page } from "@playwright/test";

export type StatFixture = {
  uid: number;
  snapshot: string;
};

export type StatColorFixtures = {
  damaged?: StatFixture;
  buffed?: StatFixture;
  reduced?: StatFixture;
};

export async function findStatColorFixtures(page: Page, maxSeed = 250): Promise<StatColorFixtures> {
  return page.evaluate(
    async ({ max }) => {
      const k = window.__kestrel!;
      const cat = k.catalog;
      const Game = k.Game;
      const deckJson = (d: (typeof cat.decks)[0]) =>
        JSON.stringify({ name: d.name, legendary: d.legendary, cards: d.cards });
      const da = deckJson(cat.decks[0]!);
      const db = deckJson(cat.decks[1] ?? cat.decks[0]!);

      const found: {
        damaged?: { uid: number; snapshot: string };
        buffed?: { uid: number; snapshot: string };
        reduced?: { uid: number; snapshot: string };
      } = {};

      const baseCard = (id: string) => cat.cards.find((c) => c.id === id);

      const check = (u: {
        uid: number;
        id: string;
        power: number;
        health: number;
        damage: number;
      }, snapshot: string) => {
        const b = baseCard(u.id);
        const bp = b?.power ?? u.power;
        const bh = b?.health ?? u.health;
        if (u.damage > 0 && !found.damaged) found.damaged = { uid: u.uid, snapshot };
        if (u.health > bh && u.damage === 0 && !found.buffed) found.buffed = { uid: u.uid, snapshot };
        if (u.power < bp && !found.reduced) found.reduced = { uid: u.uid, snapshot };
      };

      const walk = (view: {
        board: ({ uid: number; id: string; power: number; health: number; damage: number } | null)[][][];
      }, snapshot: string) => {
        for (const side of view.board) {
          for (const lane of side) {
            for (const u of lane) {
              if (u) check(u, snapshot);
            }
          }
        }
      };

      for (let s = 1; s <= max; s++) {
        if (found.damaged && found.buffed && found.reduced) break;
        const seed = String(s);
        let g: InstanceType<typeof Game>;
        try {
          g = new Game(seed, da, db);
        } catch {
          continue;
        }
        const seedNum = Number(seed);
        for (let p = 0; p < 2; p++) {
          try {
            g.mulligan(p, g.botMulligan("eager", p, seedNum + p));
          } catch {
            g.mulligan(p, 0);
          }
        }
        let rounds = 0;
        while (rounds < 30) {
          const snap = g.snapshot();
          const view = JSON.parse(g.view(-1)) as {
            phase: string;
            board: ({ uid: number; id: string; power: number; health: number; damage: number } | null)[][][];
          };
          if (view.phase === "Plan") walk(view, snap);
          if (found.damaged && found.buffed && found.reduced) break;
          if (view.phase !== "Plan") break;
          const planSeed = seedNum * 1000 + rounds;
          const pa = g.botPlan("eager", 0, planSeed);
          const pb = g.botPlan("eager", 1, planSeed + 1);
          try {
            JSON.parse(g.resolve(pa, pb));
          } catch {
            break;
          }
          const snapAfter = g.snapshot();
          const afterView = JSON.parse(g.view(-1)) as typeof view;
          if (afterView.phase === "Plan") {
            walk(afterView, snapAfter);
          }
          rounds++;
          const after = JSON.parse(g.view(-1)) as { phase: string };
          if (after.phase === "Over") break;
        }
        g.free();
      }
      return found;
    },
    { max: maxSeed },
  );
}

export async function loadSnapshot(page: Page, snapshot: string): Promise<void> {
  const fs = await import("node:fs/promises");
  const path = await import("node:path");
  const os = await import("node:os");
  const file = path.join(os.tmpdir(), `kestrel-stat-${Date.now()}.json`);
  await fs.writeFile(file, snapshot);
  await page.locator("#loadBtn").click();
  await page.locator("#loadInput").setInputFiles(file);
  await expect(page.locator("#startScreen")).toBeHidden({ timeout: 30_000 });
  const cover = page.locator("#passCover");
  const table = page.locator("#table");
  const ready = page.locator("#passCover:visible").or(page.locator("#table:visible"));
  await expect(ready).toBeVisible({ timeout: 15_000 });
  if (await cover.isVisible()) {
    await cover.click();
  }
  await expect(table).toBeVisible({ timeout: 15_000 });
  await fs.unlink(file).catch(() => {});
}