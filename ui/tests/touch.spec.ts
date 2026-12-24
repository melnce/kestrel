import { expect, test, type Locator, type Page } from "@playwright/test";
import { boot, boxesIntersect, emptyRoundHotseat, keepAll, passIfNeeded } from "./helpers.ts";

type Pt = { x: number; y: number };

async function centre(loc: Locator): Promise<Pt> {
  const b = (await loc.boundingBox())!;
  expect(b).toBeTruthy();
  return { x: b.x + b.width / 2, y: b.y + b.height / 2 };
}

/** Real touch input through the browser, so taps, holds and drags behave as on a tablet. */
async function finger(page: Page): Promise<{
  down: (p: Pt) => Promise<void>;
  move: (p: Pt) => Promise<void>;
  up: () => Promise<void>;
}> {
  const cdp = await page.context().newCDPSession(page);
  const send = (type: "touchStart" | "touchMove" | "touchEnd", points: Pt[]) =>
    cdp.send("Input.dispatchTouchEvent", { type, touchPoints: points });
  return {
    down: (p) => send("touchStart", [p]).then(() => undefined),
    move: (p) => send("touchMove", [p]).then(() => undefined),
    up: () => send("touchEnd", []).then(() => undefined),
  };
}

/** Long enough for a hold, not a tap. */
async function hold(page: Page, f: { down: (p: Pt) => Promise<void> }, p: Pt): Promise<void> {
  await f.down(p);
  await page.waitForTimeout(550);
}

async function drag(page: Page, from: Pt, to: Pt): Promise<void> {
  const f = await finger(page);
  await f.down(from);
  for (let i = 1; i <= 6; i++) {
    await f.move({ x: from.x + ((to.x - from.x) * i) / 6, y: from.y + ((to.y - from.y) * i) / 6 });
  }
  await f.up();
}

async function planningRound2(page: Page): Promise<void> {
  await boot(page);
  await page.locator("#modeSelect").selectOption("hotseat");
  await page.locator("#seedInput").fill("2");
  await page.locator("#startBtn").tap();
  await keepAll(page);
  await keepAll(page);
  await emptyRoundHotseat(page);
  await passIfNeeded(page);
  await expect(page.locator("#readyBtn")).toBeVisible();
}

async function playableUnit(page: Page): Promise<Locator> {
  const uid = await page.evaluate(() => {
    const k = (window as unknown as { __kestrel: { legal?: { play: string; hand?: number }[] } }).__kestrel;
    return k.legal?.find((p) => p.play === "unit")?.hand ?? null;
  });
  if (uid != null) return page.locator(`#bottomHand .card[data-uid="${uid}"]`);
  const units = page.locator("#bottomHand .card[data-kind='unit']:not([disabled])");
  for (let i = 0; i < (await units.count()); i++) {
    await units.nth(i).tap();
    const lit = await page.locator("#board .space.highlight").count();
    const id = await units.nth(i).getAttribute("data-uid");
    await units.nth(i).tap();
    if (lit) return page.locator(`#bottomHand .card[data-uid="${id}"]`);
  }
  throw new Error("no playable unit");
}

test.describe.configure({ timeout: 30_000 });

for (const [name, viewport] of [
  ["landscape", { width: 1280, height: 760 }],
  ["portrait", { width: 800, height: 1200 }],
] as const) {
  test.describe(`touch, tablet ${name}`, () => {
    test.use({ viewport, hasTouch: true });

    test("dragging a card onto a space plans it", async ({ page }) => {
      await planningRound2(page);
      const card = await playableUnit(page);
      const cardName = (await card.getAttribute("data-card-name"))!;
      const space = page.locator("#board .space.empty[data-p='0'][data-l='1'][data-s='1']");
      await drag(page, await centre(card), await centre(space));
      await expect(page.locator("#planList .plan-item")).toHaveCount(1);
      await expect(page.locator("#planList")).toContainText(`${cardName} at L1 S1`);
      await expect(page.locator("#dragGhost")).toHaveCount(0);
      await expect(page.locator("#cardTip")).toBeHidden();
    });

    test("dropping a card off the board puts it back", async ({ page }) => {
      await planningRound2(page);
      const card = await playableUnit(page);
      const from = await centre(card);
      await drag(page, from, { x: from.x + 60, y: from.y });
      await expect(page.locator("#planList .plan-item")).toHaveCount(0);
      await expect(page.locator("#board .highlight")).toHaveCount(0);
      await expect(page.locator("#dragGhost")).toHaveCount(0);
    });

    test("holding a card reads it without playing or selecting it", async ({ page }) => {
      await planningRound2(page);
      const card = await playableUnit(page);
      const f = await finger(page);
      await hold(page, f, await centre(card));
      const tip = page.locator("#cardTip");
      await expect(tip).toBeVisible();
      await expect(tip).toContainText((await card.getAttribute("data-card-name"))!);
      const box = (await tip.boundingBox())!;
      expect(box.x).toBeGreaterThanOrEqual(0);
      expect(box.y).toBeGreaterThanOrEqual(0);
      expect(box.x + box.width).toBeLessThanOrEqual(viewport.width);
      expect(box.y + box.height).toBeLessThanOrEqual(viewport.height);
      await f.up();
      await expect(tip).toBeHidden();
      await expect(page.locator("#board .highlight")).toHaveCount(0);
      await expect(page.locator("#planList .plan-item")).toHaveCount(0);
    });

    test("tapping a card, then a space plans it, and the popup never covers a target", async ({ page }) => {
      await planningRound2(page);
      const card = await playableUnit(page);
      await card.tap();
      const lit = page.locator("#board .space.highlight");
      expect(await lit.count()).toBeGreaterThan(0);
      const tip = page.locator("#cardTip");
      if (await tip.isVisible()) {
        const tb = (await tip.boundingBox())!;
        const bb = (await page.locator("#board").boundingBox())!;
        expect(boxesIntersect(tb, bb)).toBeFalsy();
      }
      await lit.first().tap();
      await expect(page.locator("#planList .plan-item")).toHaveCount(1);
      await expect(tip).toBeHidden();

      // A planned card can still be read, and the plan can be undone by touch.
      const planned = page.locator("#bottomHand .card[disabled]").first();
      const f = await finger(page);
      await hold(page, f, await centre(planned));
      await expect(tip).toBeVisible();
      await f.up();
      await expect(tip).toBeHidden();
      await page.locator("#planList [data-act='undo-item']").tap();
      await expect(page.locator("#planList .plan-item")).toHaveCount(0);
    });

    test("tapping a location reads it, tapping elsewhere closes it", async ({ page }) => {
      await planningRound2(page);
      const tip = page.locator("#cardTip");
      await page.locator("#board .loc-card[data-text]").first().tap();
      await expect(tip).toBeVisible();
      await page.locator("#board .space.empty").first().tap();
      await expect(tip).toBeHidden();
    });
  });
}

test("dragging works with a mouse too, and tapping the picked card again drops the pick", async ({ page }) => {
  await boot(page);
  await page.locator("#modeSelect").selectOption("hotseat");
  await page.locator("#seedInput").fill("2");
  await page.locator("#startBtn").click();
  await keepAll(page);
  await keepAll(page);
  await emptyRoundHotseat(page);
  await passIfNeeded(page);
  const units = page.locator("#bottomHand .card[data-kind='unit']:not([disabled])");
  let i = 0;
  for (; i < (await units.count()); i++) {
    await units.nth(i).click();
    if (await page.locator("#board .space.highlight").count()) break;
  }
  const card = units.nth(i);
  await card.click();
  await expect(page.locator("#board .highlight")).toHaveCount(0);
  const from = await centre(card);
  const to = await centre(page.locator("#board .space.empty[data-p='0'][data-l='2'][data-s='0']"));
  await page.mouse.move(from.x, from.y);
  await page.mouse.down();
  await page.mouse.move(to.x, to.y, { steps: 8 });
  await expect(page.locator("#dragGhost")).toBeVisible();
  await page.mouse.up();
  await expect(page.locator("#planList")).toContainText("at L2 S0");
});
