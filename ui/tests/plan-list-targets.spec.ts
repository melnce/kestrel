import { expect, test, type Page } from "@playwright/test";
import { boot } from "./helpers.ts";
import { loadSnapshot } from "./stat-seeds.ts";
import { describePlay, type DescribePlayOpts } from "../src/plan.ts";
import type { Play, Target } from "../src/types.ts";

const nameOf = (uid: number): string =>
  ({ 1: "Captain Ahab", 2: "Axe Throw", 3: "Lightning Strike", 4: "Musketeer", 5: "En Passant" }[uid] ?? `#${uid}`);

function unitPlay(hand: number, l: number, s: number, targets: Target[] = []): Play {
  return { play: "unit", hand, l, s, targets, choices: [] };
}

function spellPlay(hand: number, targets: Target[] = []): Play {
  return { play: "spell", hand, targets, choices: [] };
}

test("describePlay names character, barrier, space, and several targets", () => {
  const nameChar: DescribePlayOpts["nameChar"] = (p, l, s) =>
    p === 1 && l === 1 && s === 0 ? "Boogeyman" : null;

  expect(describePlay(unitPlay(1, 0, 2, [{ t: "char", p: 1, l: 1, s: 0 }]), nameOf, { acting: 0, nameChar })).toBe(
    "Play Captain Ahab at L0 S2 → Boogeyman",
  );
  expect(
    describePlay(spellPlay(2, [{ t: "char", p: 1, l: 1, s: 0 }]), nameOf, { acting: 0, nameChar }),
  ).toBe("Cast Axe Throw → Boogeyman");
  expect(
    describePlay(spellPlay(3, [{ t: "barrier", p: 1, l: 2 }]), nameOf, { acting: 0 }),
  ).toBe("Cast Lightning Strike → enemy barrier at L2");
  expect(describePlay(spellPlay(3, [{ t: "barrier", p: 0, l: 0 }]), nameOf, { acting: 0 })).toBe(
    "Cast Lightning Strike → your barrier at L0",
  );
  expect(
    describePlay(spellPlay(5, [{ t: "char", p: 0, l: 0, s: 0 }, { t: "space", l: 1, s: 2 }]), nameOf, {
      acting: 0,
      nameChar: (p, l, s) => (p === 0 && l === 0 && s === 0 ? "Musketeer" : null),
    }),
  ).toBe("Cast En Passant → Musketeer, L1 S2");
});

test("describePlay names an own unit planned earlier and does not leak a hidden name", () => {
  const ahab = unitPlay(1, 0, 1);
  const axe = spellPlay(2, [{ t: "char", p: 0, l: 0, s: 1 }]);
  expect(describePlay(axe, nameOf, { acting: 0, prior: [ahab], nameChar: () => null })).toBe(
    "Cast Axe Throw → Captain Ahab",
  );
  expect(
    describePlay(spellPlay(2, [{ t: "char", p: 1, l: 2, s: 0 }]), nameOf, {
      acting: 0,
      nameChar: () => null,
    }),
  ).toBe("Cast Axe Throw → L2 S0");
  expect(
    describePlay(spellPlay(2, [{ t: "char", p: 1, l: 2, s: 0 }]), nameOf, {
      acting: 0,
      nameChar: () => null,
    }).includes("Hidden Secret"),
  ).toBe(false);
});

async function buildAhabBoogeymanSnapshot(page: Page): Promise<string> {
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
        g.mulligan(p, 0);
      } catch {
        /* already mulliganed */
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
        players: {
          hand: unknown[];
          mana: number;
          max_mana: number;
        }[];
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

    snap.state.round = 2;
    snap.state.phase = "Plan";
    const well = locIdx("loc-the-well");
    snap.state.locations = [
      { id: well, revealed: true, ruined: false },
      { id: well, revealed: true, ruined: false },
      { id: well, revealed: true, ruined: false },
    ];
    let uid = snap.state.next_uid;
    const ahab = uid++;
    const boogey = makeUnit(uid++, "boogeyman", 1);
    snap.state.next_uid = uid;
    snap.state.board = [
      [
        [null, null, null],
        [null, null, null],
        [null, null, null],
      ],
      [
        [null, null, null],
        [boogey, null, null],
        [null, null, null],
      ],
    ];
    snap.state.players[0]!.hand = [
      {
        uid: ahab,
        card: idx("captain-ahab"),
        cost_delta: 0,
        temporary: false,
        discard_before_combat: null,
        muted: false,
      },
    ];
    snap.state.players[1]!.hand = [];
    snap.state.players[0]!.mana = 10;
    snap.state.players[0]!.max_mana = 10;
    snap.state.players[1]!.mana = 10;
    snap.state.players[1]!.max_mana = 10;
    return JSON.stringify(snap);
  });
}

test("plan list names the auto-picked single enemy target", async ({ page }) => {
  await boot(page);
  await page.locator("#modeSelect").selectOption("hotseat");
  const snapshot = await buildAhabBoogeymanSnapshot(page);
  await loadSnapshot(page, snapshot);

  const ahab = page.locator("#bottomHand button.card[data-card-id='captain-ahab']");
  await expect(ahab).toBeVisible();
  await ahab.click();
  const spot = page.locator("#board .space.highlight").first();
  await expect(spot).toBeVisible();
  await spot.click();

  const item = page.locator("#planList .plan-item").first();
  await expect(item).toBeVisible();
  const label = item.locator("span");
  await expect(label).toContainText("Play Captain Ahab");
  await expect(label).toContainText("Boogeyman");
  await expect(label).toContainText("→");
  const spanBox = await label.boundingBox();
  const itemBox = await item.boundingBox();
  expect(spanBox, "plan-item text is on screen").toBeTruthy();
  expect(itemBox, "plan-item is on screen").toBeTruthy();
  expect(spanBox!.width).toBeLessThanOrEqual(itemBox!.width + 1);
  await page.locator("#planPanel").screenshot({ path: "/opt/cursor/artifacts/plan-list-target.png" });
});
