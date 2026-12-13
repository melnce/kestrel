import { expect, type Page } from "@playwright/test";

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

export async function boot(page: Page): Promise<void> {
  await installArtRoute(page);
  await page.goto("/");
  await expect(page.locator("#engineVersion")).not.toHaveText("…", { timeout: 30_000 });
  await expect(page.locator("#startScreen")).toBeVisible();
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
  await skip.click();
}

export async function emptyRoundHotseat(page: Page): Promise<void> {
  await readyEmpty(page);
  await readyEmpty(page);
  await skipReveal(page);
}

export async function godView(page: Page): Promise<{
  players: { hand: { name: string }[] | { count: number } }[];
}> {
  return page.evaluate(() => {
    const k = (window as unknown as { __kestrel: { view: (v: number) => unknown } }).__kestrel;
    return k.view(-1) as { players: { hand: { name: string }[] | { count: number } }[] };
  });
}

export function namesOf(hand: { name: string }[] | { count: number }): string[] {
  return Array.isArray(hand) ? hand.map((c) => c.name) : [];
}

export async function playFirstLegalUnit(page: Page): Promise<void> {
  const units = page.locator("#bottomHand button.card[data-kind='unit']:not([disabled])");
  const n = await units.count();
  expect(n).toBeGreaterThan(0);
  let placed = false;
  for (let i = 0; i < n; i++) {
    await units.nth(i).click();
    const spots = page.locator("#board .space.highlight");
    if ((await spots.count()) === 0) continue;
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
    placed = true;
    break;
  }
  expect(placed).toBeTruthy();
}
