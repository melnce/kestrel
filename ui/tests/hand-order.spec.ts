import { expect, test } from "@playwright/test";
import { boot, keepAll, passIfNeeded } from "./helpers.ts";

type HandCard = { uid: number | null };

async function storedHandUids(page: import("@playwright/test").Page, player: 0 | 1): Promise<number[]> {
  return page.evaluate((p) => {
    const k = (
      window as unknown as {
        __kestrel: { view: (v: number) => { players: { hand: HandCard[] | { count: number } }[] } };
      }
    ).__kestrel;
    const hand = k.view(-1).players[p]!.hand;
    if (!Array.isArray(hand)) throw new Error(`player ${p} hand is hidden`);
    return hand.map((c) => {
      if (c.uid == null) throw new Error("hand uid missing");
      return c.uid;
    });
  }, player);
}

test("hand displays newest on the left; rightmost on screen is oldest", async ({ page }) => {
  await boot(page);
  await page.locator("#modeSelect").selectOption("hotseat");
  await page.locator("#seedInput").fill("2");
  await page.locator("#startBtn").click();
  await passIfNeeded(page);
  await expect(page.locator("#keepAllBtn")).toBeVisible({ timeout: 10_000 });

  const mulliganStored = await storedHandUids(page, 0);
  expect(mulliganStored.length).toBeGreaterThan(1);
  const mulliganDom = await page.locator("#bottomHand button.card:not(.back)").evaluateAll((els) =>
    els.map((e) => Number((e as HTMLElement).dataset.uid)),
  );
  expect(mulliganDom).toEqual([...mulliganStored].reverse());

  await keepAll(page);
  await keepAll(page);
  await passIfNeeded(page);
  await expect(page.locator("#readyBtn")).toBeVisible();

  const stored = await storedHandUids(page, 0);
  expect(stored.length).toBeGreaterThan(1);
  const displayed = await page.locator("#bottomHand button.card:not(.back)").evaluateAll((els) =>
    els.map((e) => Number((e as HTMLElement).dataset.uid)),
  );
  expect(displayed).toEqual([...stored].reverse());
  await page.locator("#bottomHand").screenshot({ path: "/opt/cursor/artifacts/hand_newest_on_left.png" });

  await page.locator("#readyBtn").click();
  await passIfNeeded(page);
  await expect(page.locator("#readyBtn")).toBeVisible();
  const storedOpp = await storedHandUids(page, 1);
  expect(storedOpp.length).toBeGreaterThan(1);
  const displayedOpp = await page.locator("#bottomHand button.card:not(.back)").evaluateAll((els) =>
    els.map((e) => Number((e as HTMLElement).dataset.uid)),
  );
  expect(displayedOpp).toEqual([...storedOpp].reverse());
});
