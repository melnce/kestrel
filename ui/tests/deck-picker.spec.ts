import { expect, test, type Page } from "@playwright/test";

async function openStart(page: Page): Promise<void> {
  await page.goto("/");
  await expect(page.locator("#startBtn")).toBeVisible();
  await expect(page.locator("#deckAName")).toHaveText("King of Value Trade");
}

test("deck picker lists every deck, own decks first, and marks the current one", async ({ page }) => {
  await openStart(page);
  const total = await page.locator("#deckASelect option").count();
  await page.locator("#deckAOpen").click();
  await expect(page.locator("#deckPickerTitle")).toHaveText("Choose deck A (You)");
  await expect(page.locator("#deckList .deck-row")).toHaveCount(total);
  await expect(page.locator("#deckList h3")).toHaveText([
    "My decks",
    "Starters",
    "Christmas Clash top 8",
    "Meta decks",
  ]);
  await expect(page.locator('#deckList [aria-current="true"]')).toHaveAttribute("data-file", "king-arthur.json");
  await expect(page.locator("#deckSearch")).toBeFocused();
});

test("picking a deck for either side updates its button, preview and select", async ({ page }) => {
  await openStart(page);
  for (const side of ["A", "B"]) {
    await page.locator(`#deck${side}Open`).click();
    await page.locator('#deckList [data-file="my-legion.json"]').click();
    await expect(page.locator("#deckPicker")).toBeHidden();
    await expect(page.locator(`#deck${side}Select`)).toHaveValue("my-legion.json");
    await expect(page.locator(`#deck${side}Name`)).toHaveText("My Legion");
    await expect(page.locator(`#deck${side}Preview .deck-hero-name`)).toHaveText("Legion of the Dead");
  }
});

test("search and Legendary filter narrow the list together; swap moves the names", async ({ page }) => {
  await openStart(page);
  await page.locator("#deckBOpen").click();
  const rows = page.locator("#deckList .deck-row");
  const all = await rows.count();
  // A card name written without its apostrophe, and a card that is not in any deck name.
  await page.locator("#deckSearch").fill("lil billy");
  const withBilly = await rows.count();
  expect(withBilly).toBeGreaterThan(0);
  expect(withBilly).toBeLessThan(all);
  await page.locator('#deckFilters [data-legendary="legion-of-the-dead"]').click();
  expect(await rows.count()).toBeLessThan(withBilly);
  for (const t of await rows.locator(".deck-row-text > span").allTextContents()) expect(t).toMatch(/^Legion of the Dead,/);
  await page.locator("#deckSearch").fill("no such deck");
  await expect(page.locator(".deck-none")).toBeVisible();
  await page.locator("#deckSearch").fill("stefsot legion 1st");
  await expect(rows).toHaveCount(1);
  await page.keyboard.press("Enter");
  await expect(page.locator("#deckBName")).toHaveText("stefsot Legion (Christmas Clash 1st)");
  await page.locator("#swapDecksBtn").click();
  await expect(page.locator("#deckAName")).toHaveText("stefsot Legion (Christmas Clash 1st)");
  await expect(page.locator("#deckBName")).toHaveText("King of Value Trade");
});

test("closing without a pick keeps the deck", async ({ page }) => {
  await openStart(page);
  await page.locator("#deckAOpen").click();
  await page.keyboard.press("Escape");
  await expect(page.locator("#deckPicker")).toBeHidden();
  await page.locator("#deckAOpen").click();
  await page.locator("#deckPickerClose").click();
  await expect(page.locator("#deckASelect")).toHaveValue("king-arthur.json");
});

test.describe("tablet", () => {
  test.use({ viewport: { width: 800, height: 1200 }, hasTouch: true, isMobile: true });
  test("opens without the keyboard, fits the screen and picks by tap", async ({ page }) => {
    await openStart(page);
    await page.locator("#deckAOpen").tap();
    await expect(page.locator("#deckSearch")).not.toBeFocused();
    const over = await page.locator("#deckList").evaluate((el) => el.scrollWidth - el.clientWidth);
    expect(over).toBeLessThanOrEqual(0);
    await page.locator('#deckList [data-file="my-legion.json"]').tap();
    await expect(page.locator("#deckAName")).toHaveText("My Legion");
  });
});
