import { expect, test, type Locator, type Page } from "@playwright/test";
import { boot, boxesIntersect } from "./helpers.ts";
import { loadSnapshot } from "./stat-seeds.ts";

async function buildPlanSnapshot(page: Page): Promise<Record<string, unknown>> {
  return page.evaluate(() => {
    const k = window.__kestrel!;
    const cat = k.catalog;
    const Game = k.Game;
    const deckJson = (d: (typeof cat.decks)[0]) =>
      JSON.stringify({ name: d.name, legendary: d.legendary, cards: d.cards });
    const da = deckJson(cat.decks[0]!);
    const db = deckJson(cat.decks[1] ?? cat.decks[0]!);
    const g = new Game("11", da, db);
    for (let p = 0; p < 2; p++) {
      try {
        g.mulligan(p, g.botMulligan("eager", p, 11 + p));
      } catch {
        g.mulligan(p, 0);
      }
    }
    const snap = JSON.parse(g.snapshot()) as {
      state: {
        phase: string;
        round: number;
        players: { barriers: { hp: number; max: number; respawned: boolean; shield?: boolean }[] }[];
      };
    };
    g.free();
    snap.state.phase = "Plan";
    snap.state.round = 1;
    return snap as Record<string, unknown>;
  });
}

async function buildBarrierShieldSnapshot(page: Page): Promise<string> {
  const snap = (await buildPlanSnapshot(page)) as {
    state: { players: { barriers: { shield?: boolean }[] }[] };
  };
  snap.state.players[0]!.barriers[0]!.shield = true;
  snap.state.players[1]!.barriers[2]!.shield = true;
  return JSON.stringify(snap);
}

function barrier(page: Page, p: number, l: number): Locator {
  return page.locator(`#board .barrier[data-p="${p}"][data-l="${l}"]`);
}

async function assertNoBoxOverlap(a: Locator, b: Locator, msg: string): Promise<void> {
  const ab = await a.boundingBox();
  const bb = await b.boundingBox();
  expect(ab, `${msg} a`).toBeTruthy();
  expect(bb, `${msg} b`).toBeTruthy();
  expect(boxesIntersect(ab!, bb!), msg).toBeFalsy();
}

async function runGuinevereShieldEngineFlow(page: Page): Promise<string> {
  return page.evaluate(() => {
    const k = window.__kestrel!;
    const cat = k.catalog;
    const Game = k.Game;
    const deckJson = (d: (typeof cat.decks)[0]) =>
      JSON.stringify({ name: d.name, legendary: d.legendary, cards: d.cards });
    const da = deckJson(cat.decks[0]!);
    const db = deckJson(cat.decks[1] ?? cat.decks[0]!);
    const g = new Game("42", da, db);
    for (let p = 0; p < 2; p++) {
      try {
        g.mulligan(p, g.botMulligan("eager", p, 42 + p));
      } catch {
        g.mulligan(p, 0);
      }
    }
    const snap = JSON.parse(g.snapshot()) as {
      cards: string[];
      state: {
        round: number;
        phase: string;
        priority: number;
        next_uid: number;
        board: unknown[][][];
        players: {
          hand: unknown[];
          mana: number;
          max_mana: number;
          barriers: { hp: number; max: number; respawned: boolean; shield: boolean }[];
        }[];
      };
    };
    g.free();

    const idx = (id: string) => {
      const i = snap.cards.indexOf(id);
      if (i < 0) throw new Error(`missing card ${id}`);
      return i;
    };
    const emptyLane = (): null[] => [null, null, null];
    let uid = snap.state.next_uid;
    const queenUid = uid++;
    const muskUid = uid++;
    const rooUid = uid++;
    snap.state.next_uid = uid;
    snap.state.round = 1;
    snap.state.phase = "Plan";
    snap.state.priority = 0;
    snap.state.board = [
      [emptyLane(), emptyLane(), emptyLane()],
      [emptyLane(), emptyLane(), emptyLane()],
    ];
    snap.state.players[0]!.hand = [
      {
        uid: queenUid,
        card: idx("queen-guinevere"),
        cost_delta: 0,
        temporary: false,
        discard_before_combat: null,
      },
    ];
    snap.state.players[1]!.hand = [
      {
        uid: muskUid,
        card: idx("musketeer"),
        cost_delta: 0,
        temporary: false,
        discard_before_combat: null,
      },
      {
        uid: rooUid,
        card: idx("roo"),
        cost_delta: 0,
        temporary: false,
        discard_before_combat: null,
      },
    ];
    snap.state.players[0]!.mana = 10;
    snap.state.players[0]!.max_mana = 10;
    snap.state.players[1]!.mana = 10;
    snap.state.players[1]!.max_mana = 10;

    const g2 = Game.fromSnapshot(JSON.stringify(snap));
    const pa = JSON.stringify([
      { play: "unit", hand: queenUid, l: 1, s: 0, targets: [], choices: [] },
    ]);
    const pb = JSON.stringify([
      { play: "unit", hand: muskUid, l: 0, s: 0, targets: [], choices: [] },
      { play: "unit", hand: rooUid, l: 0, s: 1, targets: [], choices: [] },
    ]);
    const result = JSON.parse(g2.resolve(pa, pb)) as {
      steps: { label: string; view: { players: { barriers: { shield: boolean; hp: number }[] }[] } }[];
    };

    let sawAllShielded = false;
    for (const step of result.steps) {
      const p0 = step.view.players[0]!.barriers;
      const p1 = step.view.players[1]!.barriers;
      if (p0.every((b) => b.shield) && p1.every((b) => !b.shield)) {
        sawAllShielded = true;
        break;
      }
    }
    if (!sawAllShielded) {
      throw new Error("never saw all P0 barriers shielded and none of P1's after Queen reveal");
    }

    const end = JSON.parse(g2.view(-1)) as {
      players: { barriers: { shield: boolean; hp: number }[] }[];
    };
    const p0b = end.players[0]!.barriers;
    if (p0b[0]!.shield !== false || p0b[0]!.hp !== 18) {
      throw new Error(`barrier 0 expected no shield and 18 HP, got shield=${p0b[0]!.shield} hp=${p0b[0]!.hp}`);
    }
    if (!p0b[1]!.shield || !p0b[2]!.shield) {
      throw new Error("barriers 1 and 2 should still have shield after one absorbed hit");
    }
    for (const b of end.players[1]!.barriers) {
      if (b.shield) throw new Error("opponent barriers must not have shield");
    }

    const out = g2.snapshot();
    g2.free();
    return out;
  });
}

test.describe("barrier shield display", () => {
  test.use({ viewport: { width: 1366, height: 768 } });

  test("snapshot shows shield class, icon, and aria on flagged barriers only", async ({ page }) => {
    await boot(page);
    await loadSnapshot(page, await buildBarrierShieldSnapshot(page));

    const shielded = [
      barrier(page, 0, 0),
      barrier(page, 1, 2),
    ];
    for (const el of shielded) {
      await expect(el).toHaveClass(/shielded/);
      await expect(el.locator(".barrier-shield")).toHaveCount(1);
      await expect(el).toHaveAttribute("aria-label", /Shield/);
    }

    const plain = [
      barrier(page, 0, 1),
      barrier(page, 0, 2),
      barrier(page, 1, 0),
      barrier(page, 1, 1),
    ];
    for (const el of plain) {
      await expect(el).not.toHaveClass(/shielded/);
      await expect(el.locator(".barrier-shield")).toHaveCount(0);
      const label = await el.getAttribute("aria-label");
      expect(label ?? "").not.toMatch(/\bShield\b/);
    }
    await expect(page.locator("#board .barrier-shield")).toHaveCount(2);
  });

  test("shield icon does not change barrier height or overlap HP bar or owner tag", async ({ page }) => {
    await boot(page);
    const snap = await buildPlanSnapshot(page);
    const plainJson = JSON.stringify(snap);
    await loadSnapshot(page, plainJson);
    const plainH = await page.evaluate(() => {
      const el = document.querySelector('#board .barrier[data-p="0"][data-l="0"]');
      return el?.getBoundingClientRect().height ?? 0;
    });

    const shieldedSnap = JSON.parse(plainJson) as {
      state: { players: { barriers: { shield?: boolean }[] }[] };
    };
    shieldedSnap.state.players[0]!.barriers[0]!.shield = true;
    await boot(page);
    await loadSnapshot(page, JSON.stringify(shieldedSnap));

    const shielded = barrier(page, 0, 0);
    await expect(shielded).toHaveClass(/shielded/);
    const shieldedH = await page.evaluate(() => {
      const el = document.querySelector('#board .barrier[data-p="0"][data-l="0"]');
      return el?.getBoundingClientRect().height ?? 0;
    });
    expect(Math.abs(shieldedH - plainH), "barrier height within 1px").toBeLessThanOrEqual(1);

    const icon = shielded.locator(".barrier-shield");
    await assertNoBoxOverlap(icon, shielded.locator(".hp-track"), "shield icon vs hp track");
    await assertNoBoxOverlap(icon, shielded.locator(".owner-tag"), "shield icon vs owner tag");
  });

  test("shielded barrier stacks HP chrome above the ::before overlay", async ({ page }) => {
    await boot(page);
    await loadSnapshot(page, await buildBarrierShieldSnapshot(page));

    const stacking = await page.evaluate(() => {
      const bar = document.querySelector("#board .barrier.shielded");
      if (!bar) return { error: "no shielded barrier" };
      const beforeZ = Number.parseInt(getComputedStyle(bar, "::before").zIndex, 10);
      const layers: Record<string, { zIndex: number; position: string }> = {};
      for (const sel of [".owner-tag", ".hp-readout", ".hp-track"]) {
        const el = bar.querySelector(sel);
        if (!el) return { error: `missing ${sel}` };
        const style = getComputedStyle(el);
        layers[sel] = { zIndex: Number.parseInt(style.zIndex, 10), position: style.position };
      }
      return { beforeZ, layers };
    });

    expect(stacking.error, stacking.error ?? "").toBeUndefined();
    expect(stacking.beforeZ).toBe(2);
    for (const sel of [".owner-tag", ".hp-readout", ".hp-track"] as const) {
      const layer = stacking.layers![sel]!;
      expect(layer.position, sel).not.toBe("static");
      expect(layer.zIndex, `${sel} above ::before`).toBeGreaterThan(stacking.beforeZ!);
    }
  });

  test("Queen Guinevere gives barrier shields then one hit consumes a single shield", async ({ page }) => {
    await boot(page);
    const snapshot = await runGuinevereShieldEngineFlow(page);
    await loadSnapshot(page, snapshot);

    await expect(barrier(page, 0, 0)).not.toHaveClass(/shielded/);
    await expect(barrier(page, 0, 1)).toHaveClass(/shielded/);
    await expect(barrier(page, 0, 2)).toHaveClass(/shielded/);
    for (let l = 0; l < 3; l++) {
      await expect(barrier(page, 1, l)).not.toHaveClass(/shielded/);
    }
    await expect(barrier(page, 0, 0).locator(".hp-readout")).toContainText("18/20");
  });
});