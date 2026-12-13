import { expect, test, type Locator, type Page } from "@playwright/test";
import { boot, keepAll, passIfNeeded, playFirstLegalUnit } from "./helpers.ts";

type Box = { x: number; y: number; width: number; height: number };

function boxesIntersect(a: Box, b: Box): boolean {
  return a.x < b.x + b.width && a.x + a.width > b.x && a.y < b.y + b.height && a.y + a.height > b.y;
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

async function planBoardAndHand(page: Page): Promise<void> {
  await boot(page);
  await page.locator("#modeSelect").selectOption("hotseat");
  await page.locator("#seedInput").fill("2");
  await page.locator("#startBtn").click();
  await keepAll(page);
  await keepAll(page);
  await passIfNeeded(page);
  await playFirstLegalUnit(page);
  await expect(page.locator("#board .space.unit").first()).toBeVisible();
  await expect(page.locator("#bottomHand button.card:not(.back)").first()).toBeVisible();
}

test.describe("alignment chip vs card name", () => {
  test.use({ viewport: { width: 1366, height: 768 } });

  test("board units and hand cards keep names clear of alignment chips", async ({ page }) => {
    await planBoardAndHand(page);
    await assertNamesClearOfAlignmentChips(page.locator("#board .space.unit"));
    await assertNamesClearOfAlignmentChips(page.locator("#bottomHand button.card:not(.back)"));
    const shot = process.env.ALIGN_SCREENSHOT;
    if (shot) await page.locator("#table").screenshot({ path: shot });
  });
});