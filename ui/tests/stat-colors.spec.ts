import { expect, test } from "@playwright/test";
import { statHealthClass, statPowerClass, unitHealthValue } from "../src/render.ts";
import type { UnitView } from "../src/types.ts";
import { boot } from "./helpers.ts";
import { findStatColorFixtures, loadSnapshot } from "./stat-seeds.ts";

test("stat class helpers cover damaged, buffed, and reduced power", () => {
  const u = (overrides: Partial<UnitView>): UnitView => ({
    uid: 1,
    id: "test",
    name: "Test",
    power: 2,
    health: 5,
    damage: 0,
    remaining: 5,
    traits: {},
    owner: 0,
    movedThisRound: false,
    text: "",
    ...overrides,
  });
  expect(statHealthClass(u({ damage: 2 }), 5)).toBe("hp stat-damaged");
  expect(statHealthClass(u({ health: 7 }), 5)).toBe("hp stat-buffed");
  expect(statHealthClass(u({}), 5)).toBe("hp");
  expect(statPowerClass(u({ power: 4 }), 2)).toBe("pow stat-buffed");
  expect(statPowerClass(u({ power: 1 }), 3)).toBe("pow stat-reduced");
  expect(unitHealthValue(u({ health: 5, damage: 2 }))).toBe(3);
});

test("board units use one-number stats with colour classes", async ({ page }) => {
  test.setTimeout(120_000);
  await boot(page);
  const fixtures = await findStatColorFixtures(page, 250);

  async function assertHp(
    fix: { uid: number; snapshot: string },
    kind: "damaged" | "buffed",
  ): Promise<void> {
    await boot(page);
    await loadSnapshot(page, fix.snapshot);
    await expect(page.locator("#table")).toBeVisible({ timeout: 15_000 });
    const hp = page.locator(`#board .space.unit[data-uid="${fix.uid}"] .stats .hp`);
    await expect(hp).toBeVisible();
    await expect(hp).toHaveClass(new RegExp(`stat-${kind}`));
    const text = (await hp.textContent())?.replace(/❤\s*/, "").trim() ?? "";
    expect(text).not.toContain("/");
    expect(/^\d+$/.test(text)).toBeTruthy();
  }

  if (fixtures.damaged) {
    await assertHp(fixtures.damaged, "damaged");
  } else {
    test.info().annotations.push({ type: "note", description: "no damaged unit in scanned seeds" });
  }

  if (fixtures.buffed) {
    await assertHp(fixtures.buffed, "buffed");
  } else {
    test.info().annotations.push({ type: "note", description: "no buffed unit in scanned seeds" });
  }

  expect(fixtures.damaged, "expected a damaged unit fixture from seeded sims").toBeTruthy();
  expect(fixtures.buffed, "expected a buffed unit fixture from seeded sims").toBeTruthy();

  if (fixtures.reduced) {
    await boot(page);
    await loadSnapshot(page, fixtures.reduced.snapshot);
    await expect(page.locator("#table")).toBeVisible({ timeout: 15_000 });
    const pow = page.locator(`#board .space.unit[data-uid="${fixtures.reduced.uid}"] .stats .pow`);
    await expect(pow).toHaveClass(/stat-reduced/);
    const text = (await pow.textContent())?.replace(/⚔\s*/, "").replace(/[▲▼]/g, "").trim() ?? "";
    expect(text).not.toContain("/");
    expect(/^\d+$/.test(text)).toBeTruthy();
  }
});