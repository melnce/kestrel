import { expect, test, type Locator, type Page } from "@playwright/test";
import { promises as fs } from "node:fs";
import { hasOngoingTrigger } from "../src/cardText.ts";
import { assertNamesClearOfAlignmentChips, boot, boxesIntersect, type Box, intersectionArea } from "./helpers.ts";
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
    const rooMoved = { ...makeUnit(uid++, "roo", 0), move_used: true };
    const handUid = uid++;
    snap.state.next_uid = uid;

    snap.state.board = [
      [
        [hare, maiden, basilisk],
        [jack, ali, null],
        [rooMoved, null, null],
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

function centerOf(b: Box): { x: number; y: number } {
  return { x: b.x + b.width / 2, y: b.y + b.height / 2 };
}

async function assertCornerOnPoint(icon: Locator, host: Locator, corner: "tl" | "tr"): Promise<void> {
  const ub = await host.boundingBox();
  const ib = await icon.boundingBox();
  expect(ub, "unit box").toBeTruthy();
  expect(ib, "icon box").toBeTruthy();
  const c = centerOf(ib!);
  const tx = corner === "tl" ? ub!.x : ub!.x + ub!.width;
  const ty = ub!.y;
  expect(Math.abs(c.x - tx), `${corner} centre x vs unit corner`).toBeLessThanOrEqual(6);
  expect(Math.abs(c.y - ty), `${corner} centre y vs unit corner`).toBeLessThanOrEqual(6);
}

async function assertDeathtouchOnBottomEdge(icon: Locator, host: Locator): Promise<void> {
  const ub = await host.boundingBox();
  const ib = await icon.boundingBox();
  expect(ub, "unit box").toBeTruthy();
  expect(ib, "icon box").toBeTruthy();
  const c = centerOf(ib!);
  const midX = ub!.x + ub!.width / 2;
  const bottomY = ub!.y + ub!.height;
  expect(Math.abs(c.x - midX), "deathtouch centre x vs unit mid").toBeLessThanOrEqual(6);
  expect(Math.abs(c.y - bottomY), "deathtouch centre y vs unit bottom").toBeLessThanOrEqual(6);
}

async function assertBetweenStatBoxes(icon: Locator, host: Locator, label: string): Promise<void> {
  const ib = await icon.boundingBox();
  const pow = await host.locator(".stats .pow").boundingBox();
  const hp = await host.locator(".stats .hp").boundingBox();
  expect(ib, `${label} box`).toBeTruthy();
  expect(pow, "attack box").toBeTruthy();
  expect(hp, "health box").toBeTruthy();
  const c = centerOf(ib!);
  const leftBox = pow!.x <= hp!.x ? pow! : hp!;
  const rightBox = pow!.x <= hp!.x ? hp! : pow!;
  expect(c.x, `${label} centre left of right stat`).toBeGreaterThan(leftBox.x + leftBox.width);
  expect(c.x, `${label} centre right of left stat`).toBeLessThan(rightBox.x);
  const statsTop = Math.min(pow!.y, hp!.y);
  const statsBot = Math.max(pow!.y + pow!.height, hp!.y + hp!.height);
  expect(c.y, `${label} centre below stats top`).toBeGreaterThanOrEqual(statsTop - 6);
  expect(c.y, `${label} centre above stats bottom`).toBeLessThanOrEqual(statsBot + 6);
}

async function assertNoBoxOverlap(a: Locator, b: Locator, msg: string): Promise<void> {
  const ab = await a.boundingBox();
  const bb = await b.boundingBox();
  expect(ab, `${msg} a`).toBeTruthy();
  expect(bb, `${msg} b`).toBeTruthy();
  expect(boxesIntersect(ab!, bb!), msg).toBeFalsy();
}

async function assertCornerIconNotClipped(page: Page, icon: Locator, host: Locator): Promise<void> {
  const ub = await host.boundingBox();
  const ib = await icon.boundingBox();
  expect(ub, "unit box").toBeTruthy();
  expect(ib, "icon box").toBeTruthy();
  const outside = { x: ib!.x + Math.min(4, ib!.width / 4), y: ib!.y + Math.min(4, ib!.height / 4) };
  expect(
    outside.x < ub!.x ||
      outside.x > ub!.x + ub!.width ||
      outside.y < ub!.y ||
      outside.y > ub!.y + ub!.height,
    "probe point should sit outside the unit box",
  ).toBeTruthy();

  const clip = await icon.evaluate((el) => {
    const r = el.getBoundingClientRect();
    const boardAncestors = new Set(["space", "lane", "lanes", "board-wrap", "spaces"]);
    let node: HTMLElement | null = el.parentElement;
    while (node && node !== document.body) {
      const id = node.id;
      const classes = node.className?.toString() ?? "";
      const isBoard =
        id === "board" ||
        id === "table" ||
        boardAncestors.has(node.classList?.[0] ?? "") ||
        [...node.classList].some((c) => boardAncestors.has(c));
      if (isBoard) {
        const st = getComputedStyle(node);
        const ox = st.overflowX;
        const oy = st.overflowY;
        if (ox === "hidden" || ox === "clip" || oy === "hidden" || oy === "clip") {
          const cr = node.getBoundingClientRect();
          const clipped =
            r.left < cr.left - 0.5 || r.top < cr.top - 0.5 || r.right > cr.right + 0.5 || r.bottom > cr.bottom + 0.5;
          if (clipped) {
            return { clipped: true, ancestor: id || classes || node.tagName };
          }
        }
      }
      if (id === "table") break;
      node = node.parentElement;
    }
    return { clipped: false, ancestor: "" };
  });
  expect(clip.clipped, `icon clipped by ${clip.ancestor}`).toBeFalsy();

  await icon.evaluate((el) => {
    (el as HTMLElement).style.pointerEvents = "auto";
    for (const n of el.querySelectorAll("*")) (n as HTMLElement).style.pointerEvents = "auto";
  });
  const hit = await page.evaluate(({ x, y }) => {
    const el = document.elementFromPoint(x, y);
    if (!el) return { ok: false, tag: "" };
    const iconEl = el.closest(".kw-icon");
    const svg = el.closest("svg");
    return {
      ok: Boolean(iconEl || (svg && svg.closest(".kw-icon"))),
      tag: `${el.tagName} ${((el as HTMLElement).className as string) || ""}`.trim(),
    };
  }, outside);
  expect(hit.ok, `outside-unit icon point hit ${hit.tag}`).toBeTruthy();
  await icon.evaluate((el) => {
    (el as HTMLElement).style.pointerEvents = "";
    for (const n of el.querySelectorAll("*")) (n as HTMLElement).style.pointerEvents = "";
  });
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
    await assertCornerOnPoint(hare.locator(".kw-first-strike"), hare, "tl");
    await assertCornerOnPoint(hare.locator(".kw-move"), hare, "tr");
    const hareBox = (await hare.boundingBox())!;
    const cornerPx = hareBox.width * 0.34;
    await assertIconSize(hare.locator(".kw-first-strike"), cornerPx, 5);
    await assertIconSize(hare.locator(".kw-move"), cornerPx, 5);
    await assertCornerIconNotClipped(page, hare.locator(".kw-first-strike"), hare);
    await assertCornerIconNotClipped(page, hare.locator(".kw-move"), hare);
    await assertNoBoxOverlap(hare.locator(".kw-first-strike"), hare.locator(".owner-tag"), "Hare TL vs owner tag");
    await assertNoBoxOverlap(hare.locator(".kw-first-strike"), hare.locator(".align-face"), "Hare TL vs align chip");
    await assertNoBoxOverlap(hare.locator(".kw-move"), hare.locator(".owner-tag"), "Hare TR vs owner tag");
    await assertNoBoxOverlap(hare.locator(".kw-move"), hare.locator(".align-face"), "Hare TR vs align chip");

    const maiden = unit(page, "shield-maiden");
    await expect(maiden).toHaveClass(/shielded/);
    await expect(maiden.locator(".kw-icon.kw-shield")).toHaveCount(0);

    const basilisk = unit(page, "basilisk");
    await expect(basilisk.locator(".kw-slot-bc .kw-deathtouch")).toHaveCount(1);
    await assertDeathtouchOnBottomEdge(basilisk.locator(".kw-deathtouch"), basilisk);
    const basiliskBox = (await basilisk.boundingBox())!;
    await assertIconSize(basilisk.locator(".kw-deathtouch"), basiliskBox.width * 0.35, 5);

    const lancelot = unit(page, "lancelot");
    await expect(lancelot.locator(".kw-icon.kw-ongoing")).toHaveCount(1);
    await expect(lancelot.locator(".kw-icon.kw-defender")).toHaveCount(0);
    await assertBetweenStatBoxes(lancelot.locator(".kw-ongoing"), lancelot, "Lancelot bolt");
    await assertIconSize(lancelot.locator(".kw-ongoing"), 20);

    const quixote = unit(page, "don-quixote");
    await expect(quixote.locator(".kw-icon.kw-defender")).toHaveCount(1);
    await expect(quixote.locator(".kw-icon.kw-ongoing")).toHaveCount(0);
    await assertCornerOnPoint(quixote.locator(".kw-defender"), quixote, "tr");
    await assertIconSize(quixote.locator(".kw-defender"), cornerPx, 5);
    await assertCornerIconNotClipped(page, quixote.locator(".kw-defender"), quixote);
    await assertNoBoxOverlap(quixote.locator(".kw-defender"), quixote.locator(".owner-tag"), "Quixote TR vs owner tag");
    await assertNoBoxOverlap(quixote.locator(".kw-defender"), quixote.locator(".align-face"), "Quixote TR vs align chip");

    const four = unit(page, "musketeer");
    await expect(four.locator(".kw-slot-tl .kw-icon")).toHaveCount(3);
    await expect(four.locator(".kw-slot-tl .kw-more")).toHaveText("+1");
    await expect(four.locator(".kw-icon.kw-snipe")).toHaveAttribute("title", "Snipe 2");
    await assertCornerOnPoint(four.locator(".kw-first-strike"), four, "tl");
    await assertCornerIconNotClipped(page, four.locator(".kw-first-strike"), four);
    await assertNoBoxOverlap(four.locator(".kw-first-strike"), four.locator(".owner-tag"), "Musketeer TL vs owner tag");
    await assertNoBoxOverlap(four.locator(".kw-first-strike"), four.locator(".align-face"), "Musketeer TL vs align chip");
    const tlIcons = four.locator(".kw-slot-tl .kw-icon");
    const firstTl = await tlIcons.nth(0).boundingBox();
    const secondTl = await tlIcons.nth(1).boundingBox();
    expect(firstTl && secondTl, "stacked TL icons").toBeTruthy();
    expect(secondTl!.y, "second TL icon fans downward").toBeGreaterThan(firstTl!.y + 4);

    const jack = unit(page, "jack-in-the-box");
    await expect(jack.locator(".kw-icon.kw-on-death")).toHaveCount(1);
    await expect(jack.locator(".kw-icon.kw-ongoing")).toHaveCount(0);
    await assertIconSize(jack.locator(".kw-on-death"), 20);
    await assertBetweenStatBoxes(jack.locator(".kw-on-death"), jack, "Jack skull");

    const ali = unit(page, "ali-baba");
    await expect(ali.locator(".kw-stun .kw-sparkle")).toHaveCount(8);
    await expect(ali.locator(".kw-icon.kw-ongoing")).toHaveCount(1);

    for (const id of ["hare", "shield-maiden", "basilisk", "lancelot", "don-quixote", "musketeer"]) {
      await assertStatsHitTestable(page, unit(page, id));
    }
    await assertNamesClearOfAlignmentChips(page.locator("#board .space.unit"));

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
    await expect(tip.locator(".ct-kw-move svg")).toBeVisible();
    await expect(tip.locator(".ct-kw-move svg path[fill='#fff']")).toHaveCount(1);
    const tipShot = test.info().outputPath("hare-tooltip-move.png");
    await tip.screenshot({ path: tipShot });
    await fs.copyFile(tipShot, "/opt/cursor/artifacts/hare-tooltip-move.png");
    const moveShot = test.info().outputPath("hare-move-icon.png");
    await hare.locator(".kw-icon.kw-move").screenshot({ path: moveShot });
    await fs.copyFile(moveShot, "/opt/cursor/artifacts/hare-move-icon.png");
  });

  test("moved unit hides the Move boot icon", async ({ page }) => {
    await boot(page);
    await page.locator("#modeSelect").selectOption("hotseat");
    const raw = await buildFieldFixture(page);
    await loadSnapshot(page, raw.snapshot);
    const hare = unit(page, "hare");
    await expect(hare.locator(".kw-move")).toHaveCount(1);
    const roo = unit(page, "roo");
    await expect(roo).toBeVisible();
    await expect(roo.locator(".kw-move")).toHaveCount(0);
    const shot = test.info().outputPath("move-used-boot.png");
    await page.locator(".lanes").screenshot({ path: shot });
    await fs.copyFile(shot, "/opt/cursor/artifacts/move-used-boot.png");
  });
});
