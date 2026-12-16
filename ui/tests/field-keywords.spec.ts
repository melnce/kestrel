import { expect, test, type Locator, type Page } from "@playwright/test";
import { promises as fs } from "node:fs";
import { hasOngoingTrigger } from "../src/cardText.ts";
import { boot, type Box, intersectionArea } from "./helpers.ts";
import { loadSnapshot } from "./stat-seeds.ts";

type FieldFixture = {
  snapshot: string;
  boltCards: { id: string; name: string; text: string }[];
};

async function buildFieldFixture(page: Page): Promise<FieldFixture> {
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
        board: unknown[][][];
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
    const makeUnit = (uid: number, id: string, owner: number, traitOver: Record<string, unknown> = {}) => {
      const c = def(id);
      return {
        uid,
        card: idx(id),
        owner,
        power: c.power,
        health: c.health,
        damage: 0,
        traits: { ...emptyTraits, ...c.traits, ...traitOver },
        moved_this_round: false,
      };
    };

    snap.state.round = 1;
    snap.state.phase = "Plan";
    let uid = snap.state.next_uid;
    const hare = makeUnit(uid++, "hare", 0);
    const maiden = makeUnit(uid++, "shield-maiden", 0);
    const basilisk = makeUnit(uid++, "basilisk", 0);
    const lancelot = makeUnit(uid++, "lancelot", 1);
    const quixote = makeUnit(uid++, "don-quixote", 1);
    const fourKw = makeUnit(uid++, "musketeer", 1, {
      firstStrike: true,
      doubleAttack: true,
      trample: true,
      snipe: 2,
    });
    const jack = makeUnit(uid++, "jack-in-the-box", 0);
    const ali = makeUnit(uid++, "ali-baba", 0, { stun: true });
    const handUid = uid++;
    snap.state.next_uid = uid;

    snap.state.board = [
      [
        [hare, maiden, basilisk],
        [jack, ali, null],
        [null, null, null],
      ],
      [
        [lancelot, quixote, fourKw],
        [null, null, null],
        [null, null, null],
      ],
    ];

    const pl0 = snap.state.players[0]!;
    pl0.hand = [
      {
        uid: handUid,
        card: idx("musketeer"),
        cost_delta: 0,
        temporary: false,
        discard_before_combat: null,
      },
    ];
    pl0.mana = 10;
    pl0.max_mana = 10;

    const boltCards = cat.cards
      .filter((c) => c.kind === "unit")
      .filter((c) => {
        /* filled in the test via hasOngoingTrigger import */
        return Boolean(c.text);
      })
      .map((c) => ({ id: c.id, name: c.name, text: c.text }));

    return { snapshot: JSON.stringify(snap), boltCards };
  });
}

function unit(page: Page, id: string): Locator {
  return page.locator(`#board .space.unit[data-card-id="${id}"]`);
}

async function assertIconSize(icon: Locator, px: number, slack = 3): Promise<void> {
  const b = await icon.boundingBox();
  expect(b, "icon size box").toBeTruthy();
  expect(b!.width, `icon width ~${px}px`).toBeGreaterThanOrEqual(px - slack);
  expect(b!.width, `icon width ~${px}px`).toBeLessThanOrEqual(px + slack);
  expect(b!.height, `icon height ~${px}px`).toBeGreaterThanOrEqual(px - slack);
  expect(b!.height, `icon height ~${px}px`).toBeLessThanOrEqual(px + slack);
}

async function assertCorner(icon: Locator, host: Locator, corner: "tl" | "tr" | "bc"): Promise<void> {
  const ub = await host.boundingBox();
  const ib = await icon.boundingBox();
  expect(ub, "unit box").toBeTruthy();
  expect(ib, "icon box").toBeTruthy();
  const cx = ib!.x + ib!.width / 2;
  const cy = ib!.y + ib!.height / 2;
  const midX = ub!.x + ub!.width / 2;
  const midY = ub!.y + ub!.height / 2;
  if (corner === "tl") {
    expect(cx, "top-left x").toBeLessThan(midX);
    expect(cy, "top-left y").toBeLessThan(midY);
  } else if (corner === "tr") {
    expect(cx, "top-right x").toBeGreaterThan(midX);
    expect(cy, "top-right y").toBeLessThan(midY);
  } else {
    expect(Math.abs(cx - midX), "bottom-centre x").toBeLessThan(ub!.width * 0.28);
    expect(cy, "bottom-centre y").toBeGreaterThan(midY);
  }
}

async function assertStatsHitTestable(page: Page, host: Locator): Promise<void> {
  const pow = host.locator(".stats .pow");
  const hp = host.locator(".stats .hp");
  await expect(pow).toBeVisible();
  await expect(hp).toBeVisible();
  const icons = host.locator(".kw-icon");
  const n = await icons.count();
  const powBox = (await pow.boundingBox()) as Box;
  const hpBox = (await hp.boundingBox()) as Box;
  expect(powBox).toBeTruthy();
  expect(hpBox).toBeTruthy();
  for (let i = 0; i < n; i++) {
    const ib = await icons.nth(i).boundingBox();
    if (!ib) continue;
    const powCover = intersectionArea(powBox, ib) / (powBox.width * powBox.height);
    const hpCover = intersectionArea(hpBox, ib) / (hpBox.width * hpBox.height);
    expect(powCover, `icon ${i} fully covers attack`).toBeLessThan(0.95);
    expect(hpCover, `icon ${i} fully covers health`).toBeLessThan(0.95);
  }

  const hitStat = async (box: Box, kind: string) => {
    const hit = await page.evaluate(
      ({ x, y }) => {
        const el = document.elementFromPoint(x, y);
        if (!el) return { ok: false, tag: "" };
        const stats = el.closest(".stats");
        const unitEl = el.closest(".space.unit");
        return { ok: Boolean(stats || unitEl), tag: (el as HTMLElement).className ?? "" };
      },
      { x: box.x + box.width / 2, y: box.y + box.height / 2 },
    );
    expect(hit.ok, `${kind} centre is not hit-testable (${hit.tag})`).toBeTruthy();
  };
  await hitStat(powBox, "attack");
  await hitStat(hpBox, "health");
}

test.describe("board field keyword icons", () => {
  test.use({ viewport: { width: 1366, height: 768 }, deviceScaleFactor: 2 });

  test("slots, shield, bolt, +N pip, readable stats, no board .badge chips", async ({ page }) => {
    await boot(page);
    await page.locator("#modeSelect").selectOption("hotseat");
    const raw = await buildFieldFixture(page);
    const boltCards = raw.boltCards
      .filter((c) => hasOngoingTrigger(c.text))
      .map((c) => ({ id: c.id, name: c.name }))
      .sort((a, b) => a.name.localeCompare(b.name) || a.id.localeCompare(b.id));
    await fs.mkdir("/opt/cursor/artifacts", { recursive: true });
    await fs.writeFile(
      "/opt/cursor/artifacts/bolt-cards.txt",
      boltCards.map((c) => `${c.name} (${c.id})`).join("\n") + "\n",
    );

    const ids = new Set(boltCards.map((c) => c.id));
    expect(ids.has("lancelot")).toBeTruthy();
    expect(ids.has("mulan")).toBeTruthy();
    expect(ids.has("ali-baba")).toBeTruthy();
    expect(ids.has("don-quixote")).toBeFalsy();
    expect(ids.has("red-knight")).toBeFalsy();
    expect(ids.has("jack-in-the-box")).toBeFalsy();
    expect(ids.has("musketeer")).toBeFalsy();
    expect(ids.has("hare")).toBeFalsy();

    await loadSnapshot(page, raw.snapshot);
    await expect(page.locator("#table")).toBeVisible();
    await expect(page.locator("#board .space.unit .badge")).toHaveCount(0);
    expect(await page.locator("#bottomHand button.card .badge").count()).toBeGreaterThan(0);

    const hare = unit(page, "hare");
    await expect(hare).toBeVisible();
    await expect(hare.locator(".kw-slot-tl .kw-first-strike")).toHaveCount(1);
    await expect(hare.locator(".kw-slot-tr .kw-move")).toHaveCount(1);
    await expect(hare.locator(".kw-icon.kw-first-strike")).toHaveAttribute("title", "First Strike");
    await expect(hare.locator(".kw-icon.kw-move")).toHaveAttribute("aria-label", "Move");
    await expect(hare).toHaveAttribute("aria-label", /First Strike/);
    await expect(hare).toHaveAttribute("aria-label", /Move/);
    await assertCorner(hare.locator(".kw-first-strike"), hare, "tl");
    await assertCorner(hare.locator(".kw-move"), hare, "tr");
    await assertIconSize(hare.locator(".kw-first-strike"), 26);
    await assertIconSize(hare.locator(".kw-move"), 26);

    const maiden = unit(page, "shield-maiden");
    await expect(maiden).toHaveClass(/shielded/);
    await expect(maiden.locator(".kw-icon.kw-shield")).toHaveCount(0);

    const basilisk = unit(page, "basilisk");
    await expect(basilisk.locator(".kw-slot-bc .kw-deathtouch")).toHaveCount(1);
    await assertCorner(basilisk.locator(".kw-deathtouch"), basilisk, "bc");
    await assertIconSize(basilisk.locator(".kw-deathtouch"), 28);

    const lancelot = unit(page, "lancelot");
    await expect(lancelot.locator(".kw-icon.kw-ongoing")).toHaveCount(1);
    await expect(lancelot.locator(".kw-icon.kw-defender")).toHaveCount(0);
    await assertCorner(lancelot.locator(".kw-ongoing"), lancelot, "bc");
    await assertIconSize(lancelot.locator(".kw-ongoing"), 20);

    const quixote = unit(page, "don-quixote");
    await expect(quixote.locator(".kw-icon.kw-defender")).toHaveCount(1);
    await expect(quixote.locator(".kw-icon.kw-ongoing")).toHaveCount(0);
    await assertCorner(quixote.locator(".kw-defender"), quixote, "tr");
    await assertIconSize(quixote.locator(".kw-defender"), 26);

    const four = unit(page, "musketeer");
    await expect(four.locator(".kw-slot-tl .kw-icon")).toHaveCount(3);
    await expect(four.locator(".kw-slot-tl .kw-more")).toHaveText("+1");
    await expect(four.locator(".kw-icon.kw-snipe")).toHaveAttribute("title", "Snipe 2");

    const jack = unit(page, "jack-in-the-box");
    await expect(jack.locator(".kw-icon.kw-on-death")).toHaveCount(1);
    await expect(jack.locator(".kw-icon.kw-ongoing")).toHaveCount(0);
    await assertIconSize(jack.locator(".kw-on-death"), 20);

    const ali = unit(page, "ali-baba");
    await expect(ali.locator(".kw-stun .kw-sparkle")).toHaveCount(8);
    await expect(ali.locator(".kw-icon.kw-ongoing")).toHaveCount(1);

    for (const id of ["hare", "shield-maiden", "basilisk", "lancelot", "don-quixote", "musketeer"]) {
      await assertStatsHitTestable(page, unit(page, id));
    }

    const noScroll = await page.evaluate(() => document.documentElement.scrollHeight <= window.innerHeight + 1);
    expect(noScroll, "1366x768 layout should not grow a page scroll").toBeTruthy();

    const shot = test.info().outputPath("field-keywords-lane.png");
    await page.locator(".lane").first().screenshot({ path: shot });
    await fs.copyFile(shot, "/opt/cursor/artifacts/field-keywords-lane.png");
    const boardShot = test.info().outputPath("field-keywords-board.png");
    await page.locator(".lanes").screenshot({ path: boardShot });
    await fs.copyFile(boardShot, "/opt/cursor/artifacts/field-keywords-board.png");

    await hare.hover();
    const tip = page.locator("#cardTip");
    await expect(tip).toBeVisible();
    await expect(tip).toContainText(/First Strike/);
  });
});
