import { expect, test, type Page } from "@playwright/test";
import { assertNamesClearOfAlignmentChips, boot, keepAll, passIfNeeded, playFirstLegalUnit } from "./helpers.ts";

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