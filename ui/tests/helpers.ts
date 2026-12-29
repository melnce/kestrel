import { expect, type Locator, type Page } from "@playwright/test";

export type Box = { x: number; y: number; width: number; height: number };

export function boxesIntersect(a: Box, b: Box): boolean {
  return a.x < b.x + b.width && a.x + a.width > b.x && a.y < b.y + b.height && a.y + a.height > b.y;
}

export function intersectionArea(a: Box, b: Box): number {
  const w = Math.max(0, Math.min(a.x + a.width, b.x + b.width) - Math.max(a.x, b.x));
  const h = Math.max(0, Math.min(a.y + a.height, b.y + b.height) - Math.max(a.y, b.y));
  return w * h;
}

export async function assertNamesClearOfAlignmentChips(cards: Locator): Promise<void> {
  const count = await cards.count();
  expect(count).toBeGreaterThan(0);
  for (let i = 0; i < count; i++) {
    const card = cards.nth(i);
    const name = card.locator(".card-name");
    const chip = card.locator(".align-face");
    await expect(name).toBeVisible();
    await expect(chip).toBeVisible();
    const nb = await name.boundingBox();
    const cb = await chip.boundingBox();
    expect(nb, `name bounding box for card ${i}`).toBeTruthy();
    expect(cb, `alignment chip bounding box for card ${i}`).toBeTruthy();
    const nameLabel = (await name.textContent())?.trim() ?? `#${i}`;
    expect(
      boxesIntersect(nb!, cb!),
      `“${nameLabel}” overlaps its alignment chip (1366×768 layout)`,
    ).toBeFalsy();
  }
}

/** One known slug that tests serve as a 1×1 PNG; every other art URL 404s. */
export const ART_OK_ID = "ali-baba";

const PIXEL_PNG = Buffer.from(
  "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mP8z8BQDwAEhQGAhKmMIQAAAABJRU5ErkJggg==",
  "base64",
);

export async function installArtRoute(page: Page): Promise<void> {
  await page.route("https://originsmeta.com/**", async (route) => {
    const url = route.request().url();
    if (url.includes(`/cards/art/${ART_OK_ID}.webp`)) {
      await route.fulfill({ status: 200, contentType: "image/png", body: PIXEL_PNG });
      return;
    }
    await route.fulfill({ status: 404, contentType: "text/plain", body: "not found" });
  });
}

export type BootOpts = { mode?: "hotseat" | "watch" | "vs-bot" };

export async function boot(page: Page, opts?: BootOpts): Promise<void> {
  await installArtRoute(page);
  await page.goto("/");
  await expect(page.locator("#engineVersion")).not.toHaveText("…", { timeout: 30_000 });
  await expect(page.locator("#startScreen")).toBeVisible();
  if (opts?.mode) {
    await page.locator("#modeSelect").selectOption(opts.mode);
  }
}

export async function passIfNeeded(page: Page): Promise<void> {
  const cover = page.locator("#passCover");
  if (await cover.isVisible()) {
    await cover.click();
  }
}

export async function keepAll(page: Page): Promise<void> {
  await passIfNeeded(page);
  await expect(page.locator("#keepAllBtn")).toBeVisible({ timeout: 10_000 });
  await page.locator("#keepAllBtn").click();
}

export async function readyEmpty(page: Page): Promise<void> {
  await passIfNeeded(page);
  await expect(page.locator("#readyBtn")).toBeVisible({ timeout: 10_000 });
  await page.locator("#readyBtn").click();
}

export async function skipReveal(page: Page): Promise<void> {
  const skip = page.locator("#revealSkip");
  await expect(skip).toBeVisible({ timeout: 10_000 });
  await expect(skip).toBeEnabled({ timeout: 10_000 });
  await skip.click();
}

export async function emptyRoundHotseat(page: Page): Promise<void> {
  await readyEmpty(page);
  await readyEmpty(page);
  await skipReveal(page);
}

export async function godView(page: Page): Promise<{
  players: { hand: { name: string }[] | { count: number }; legendary?: string }[];
}> {
  return page.evaluate(() => {
    const k = (window as unknown as { __kestrel: { view: (v: number) => unknown } }).__kestrel;
    return k.view(-1) as {
      players: { hand: { name: string }[] | { count: number }; legendary?: string }[];
    };
  });
}

export function namesOf(hand: { name: string }[] | { count: number }): string[] {
  return Array.isArray(hand) ? hand.map((c) => c.name) : [];
}

/** Three-pigs vs king-arthur, keep-all: A's opening hand has two Rumples.
 * Remapped with A76 weighted location draws (was seed 16, two Bagheeras). */
export const DUP_UNIT_SEED = "2";

export async function duplicateUnitInHand(page: Page): Promise<{ cardId: string; secondUid: number }> {
  return page.evaluate(() => {
    type HandCard = { uid: number | null; id: string; kind: string };
    const k = (
      window as unknown as { __kestrel: { view: (v: number) => { players: { hand: HandCard[] | { count: number } }[] } } }
    ).__kestrel;
    const hand = k.view(-1).players[0]!.hand;
    if (!Array.isArray(hand)) throw new Error("A's hand is hidden");
    const byId = new Map<string, number[]>();
    for (const c of hand) {
      if (c.kind !== "unit" || c.uid == null) continue;
      const list = byId.get(c.id) ?? [];
      list.push(c.uid);
      byId.set(c.id, list);
    }
    for (const [cardId, uids] of byId) {
      if (uids.length >= 2) return { cardId, secondUid: uids[1]! };
    }
    throw new Error("no duplicate unit in A's opening hand");
  });
}

export async function playFirstLegalUnit(page: Page): Promise<{ l: number; s: number; name: string }> {
  const units = page.locator("#bottomHand button.card[data-kind='unit']:not([disabled])");
  const n = await units.count();
  expect(n).toBeGreaterThan(0);
  let placed: { l: number; s: number; name: string } | null = null;
  for (let i = 0; i < n; i++) {
    await units.nth(i).click();
    const spots = page.locator("#board .space.highlight");
    if ((await spots.count()) === 0) continue;
    const name = (await units.nth(i).getAttribute("data-card-name")) ?? "";
    const l = Number(await spots.first().getAttribute("data-l"));
    const s = Number(await spots.first().getAttribute("data-s"));
    await spots.first().click();
    for (let step = 0; step < 8; step++) {
      const choices = page.locator("#choiceRow button");
      if (await choices.count()) {
        await choices.first().click();
        continue;
      }
      const more = page.locator("#board .space.highlight");
      if (await more.count()) {
        await more.first().click();
        continue;
      }
      const bars = page.locator("#board .barrier.highlight");
      if (await bars.count()) {
        await bars.first().click();
        continue;
      }
      break;
    }
    placed = { l, s, name };
    break;
  }
  expect(placed).toBeTruthy();
  return placed!;
}
