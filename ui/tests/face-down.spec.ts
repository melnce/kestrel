import { expect, test } from "@playwright/test";
import {
  boot,
  godView,
  keepAll,
  namesOf,
  passIfNeeded,
  playFirstLegalUnit,
} from "./helpers.ts";

type Play = { play: string; hand?: number; l?: number; s?: number };

async function trimBotToOneUnit(page: import("@playwright/test").Page): Promise<{
  name: string;
  l: number;
  s: number;
  legendary: string;
}> {
  return page.evaluate(() => {
    type HandCard = { uid: number | null; name: string };
    const k = (
      window as unknown as {
        __kestrel: {
          view: (v: number) => { players: { hand: HandCard[] | { count: number }; legendary: string }[] };
          catalog: { cards: { id: string; name: string }[] };
          plans: () => [Play[], Play[]];
          setPlan: (p: 0 | 1, plan: Play[]) => void;
        };
      }
    ).__kestrel;
    const view = k.view(-1);
    const bot = 1;
    const unit = k.plans()[bot]!.find((p) => p.play === "unit");
    if (!unit || unit.l == null || unit.s == null) throw new Error("bot has no unit play");
    k.setPlan(bot, [unit]);
    const hand = view.players[bot]!.hand;
    const card = Array.isArray(hand) ? hand.find((c) => c.uid === unit.hand) : undefined;
    if (!card?.name) throw new Error("bot unit name missing from god view");
    const legId = view.players[bot]!.legendary;
    const legendary = k.catalog.cards.find((c) => c.id === legId)?.name ?? "";
    return { name: card.name, l: unit.l, s: unit.s, legendary };
  });
}

async function expectFaceDownSpace(
  page: import("@playwright/test").Page,
  p: number,
  l: number,
  s: number,
): Promise<void> {
  const space = page.locator(`#board .space[data-p="${p}"][data-l="${l}"][data-s="${s}"]`);
  await expect(space).toHaveClass(/card/);
  await expect(space).toHaveClass(/back/);
  await expect(space).not.toHaveAttribute("data-card-name");
  await expect(space).toHaveAttribute("aria-label", /Face-down/);
}

test("hot-seat: reveal-start shows two face-down backs, then each play flips one", async ({ page }) => {
  await boot(page);
  await page.locator("#modeSelect").selectOption("hotseat");
  await page.locator("#seedInput").fill("2");
  await page.locator("#startBtn").click();
  await keepAll(page);
  await keepAll(page);
  await passIfNeeded(page);
  const a = await playFirstLegalUnit(page);
  await page.locator("#readyBtn").click();
  await passIfNeeded(page);
  const b = await playFirstLegalUnit(page);
  await page.locator("#readyBtn").click();
  await expect(page.locator("#revealBar")).toBeVisible({ timeout: 10_000 });
  await expect(page.locator("#stepLabel")).toContainText("placed face-down");
  await expect(page.locator("#board .space.card.back")).toHaveCount(2);
  await expectFaceDownSpace(page, 0, a.l, a.s);
  await expectFaceDownSpace(page, 1, b.l, b.s);
  await page.locator("#table").screenshot({ path: "/opt/cursor/artifacts/reveal-start-face-down.png" });

  const pri = ((await page.locator("#priorityPlayer").textContent()) ?? "").trim();
  await page.locator("#revealNext").click();
  if (pri === "A") {
    await expect(page.locator(`#board .space.card.back[data-p="0"]`)).toHaveCount(0);
    await expect(page.locator(`#board .space.card.back[data-p="1"]`)).toHaveCount(1);
    await expect(page.locator(`#board .space[data-p="0"][data-l="${a.l}"][data-s="${a.s}"]`)).toHaveClass(/changed/);
  } else {
    await expect(page.locator(`#board .space.card.back[data-p="1"]`)).toHaveCount(0);
    await expect(page.locator(`#board .space.card.back[data-p="0"]`)).toHaveCount(1);
    await expect(page.locator(`#board .space[data-p="1"][data-l="${b.l}"][data-s="${b.s}"]`)).toHaveClass(/changed/);
  }
  await page.locator("#revealNext").click();
  await expect(page.locator("#board .space.card.back")).toHaveCount(0);
});

test("vs-bot: reveal-start shows two backs and does not leak the bot unit name", async ({ page }) => {
  await boot(page);
  await page.locator("#modeSelect").selectOption("vs-bot");
  await page.locator("#humanSideSelect").selectOption("a");
  await page.locator("#vsBotPolicy").selectOption("eager");
  await expect(page.locator("#showBotHandToggle")).not.toBeChecked();
  await page.locator("#seedInput").fill("5");
  await page.locator("#startBtn").click();
  await keepAll(page);
  await expect(page.locator("#readyBtn")).toBeVisible({ timeout: 15_000 });
  const a = await playFirstLegalUnit(page);
  await expect(page.locator("#botThinking")).toBeHidden({ timeout: 60_000 });
  await expect
    .poll(async () =>
      page.evaluate(() => {
        const k = (window as unknown as { __kestrel: { plans: () => { play: string }[][] } }).__kestrel;
        return k.plans()[1]?.some((p) => p.play === "unit") ?? false;
      }),
    )
    .toBeTruthy();
  const bot = await trimBotToOneUnit(page);
  await page.locator("#readyBtn").click();
  await expect(page.locator("#revealBar")).toBeVisible({ timeout: 10_000 });
  await expect(page.locator("#stepLabel")).toContainText("placed face-down");
  await expect(page.locator("#board .space.card.back")).toHaveCount(2);
  await expectFaceDownSpace(page, 0, a.l, a.s);
  await expectFaceDownSpace(page, 1, bot.l, bot.s);
  if (bot.name !== bot.legendary) {
    await expect(page.locator(`#board [data-card-name="${bot.name}"]`)).toHaveCount(0);
    await expect(page.locator("#stepList")).not.toContainText(bot.name);
    await expect(page.locator("#board")).not.toContainText(bot.name);
  }

  const pri = ((await page.locator("#priorityPlayer").textContent()) ?? "").trim();
  await page.locator("#revealNext").click();
  if (pri === "A") {
    await expect(page.locator(`#board .space.card.back[data-p="0"]`)).toHaveCount(0);
    await expect(page.locator(`#board .space.card.back[data-p="1"]`)).toHaveCount(1);
  } else {
    await expect(page.locator(`#board .space.card.back[data-p="1"]`)).toHaveCount(0);
    await expect(page.locator(`#board .space.card.back[data-p="0"]`)).toHaveCount(1);
  }
  await page.locator("#revealNext").click();
  await expect(page.locator("#board .space.card.back")).toHaveCount(0);
});

test("vs-bot: bot Legendary is public while the rest of the hand stays hidden", async ({ page }) => {
  await boot(page);
  await page.locator("#modeSelect").selectOption("vs-bot");
  await page.locator("#humanSideSelect").selectOption("a");
  await page.locator("#vsBotPolicy").selectOption("eager");
  await expect(page.locator("#showBotHandToggle")).not.toBeChecked();
  await page.locator("#seedInput").fill("5");
  await page.locator("#startBtn").click();
  await keepAll(page);
  await expect(page.locator("#readyBtn")).toBeVisible({ timeout: 15_000 });
  const god = await godView(page);
  const cat = await page.evaluate(
    () => (window as unknown as { __kestrel: { catalog: { cards: { id: string; name: string }[] } } }).__kestrel.catalog,
  );
  const nameOfId = (id: string | undefined): string => cat.cards.find((c) => c.id === id)?.name ?? "";
  const botLeg = nameOfId(god.players[1]!.legendary);
  expect(botLeg).not.toBe("");
  await expect(page.locator("#topLegendary [data-card-name]")).toHaveAttribute("data-card-name", botLeg);
  await expect(page.locator("#topHand [data-card-name]")).toHaveCount(0);
  const aNames = new Set(namesOf(god.players[0]!.hand));
  aNames.add(nameOfId(god.players[0]!.legendary));
  aNames.add(botLeg);
  for (const name of namesOf(god.players[1]!.hand)) {
    if (aNames.has(name)) continue;
    await expect(page.locator(`[data-card-name="${name}"]`)).toHaveCount(0);
  }
});
