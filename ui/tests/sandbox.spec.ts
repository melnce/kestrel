import { expect, test } from "@playwright/test";
import { artUrl } from "../src/art.ts";
import {
  ART_OK_ID,
  boot,
  DUP_UNIT_SEED,
  duplicateUnitInHand,
  emptyRoundHotseat,
  godView,
  keepAll,
  namesOf,
  passIfNeeded,
  playFirstLegalUnit,
  readyEmpty,
  skipReveal,
} from "./helpers.ts";

test("hot-seat empty plans reach round 3 without leaking B's hand", async ({ page }) => {
  await boot(page);
  await page.locator("#modeSelect").selectOption("hotseat");
  await page.locator("#seedInput").fill("1");
  await page.locator("#startBtn").click();
  await keepAll(page);
  await keepAll(page);
  await emptyRoundHotseat(page);
  await emptyRoundHotseat(page);
  await passIfNeeded(page);
  await expect(page.locator("#roundNumber")).toHaveText("3");
  await expect(page.locator("#readyBtn")).toBeVisible();
  const god = await godView(page);
  const cat = await page.evaluate(
    () => (window as unknown as { __kestrel: { catalog: { cards: { id: string; name: string }[] } } }).__kestrel.catalog,
  );
  const nameOfId = (id: string | undefined): string | undefined => cat.cards.find((c) => c.id === id)?.name;
  const publicNames = new Set(
    [nameOfId(god.players[0]!.legendary), nameOfId(god.players[1]!.legendary), ...namesOf(god.players[0]!.hand)].filter(
      (n): n is string => Boolean(n),
    ),
  );
  const bNames = namesOf(god.players[1]!.hand);
  for (const name of bNames) {
    if (publicNames.has(name)) continue;
    // Start-screen <option> labels can contain the same names (meta decks). Scope
    // to the table, visible tooltip, and plan list so a real leak still fails.
    const leak = page.locator("#table, #cardTip:not([hidden]), #planPanel");
    await expect(leak.locator(`text=${name}`)).toHaveCount(0);
    await expect(page.locator(`[data-card-name="${name}"]`)).toHaveCount(0);
  }
});

test("hot-seat A plays a highlighted unit onto the board", async ({ page }) => {
  await boot(page);
  await page.locator("#modeSelect").selectOption("hotseat");
  await page.locator("#seedInput").fill("2");
  await page.locator("#startBtn").click();
  await keepAll(page);
  await keepAll(page);
  await passIfNeeded(page);
  await expect(page.locator("#readyBtn")).toBeVisible();
  const units = page.locator("#bottomHand button.card[data-kind='unit']");
  const n = await units.count();
  expect(n).toBeGreaterThan(0);
  let placed = "";
  for (let i = 0; i < n; i++) {
    await units.nth(i).click();
    const spots = page.locator("#board .space.highlight");
    if ((await spots.count()) === 0) continue;
    placed = (await units.nth(i).getAttribute("data-card-name")) ?? "";
    await spots.first().click();
    const choices = page.locator("#choiceRow button");
    if (await choices.count()) await choices.first().click();
    break;
  }
  expect(placed).not.toBe("");
  await page.locator("#readyBtn").click();
  await readyEmpty(page);
  await skipReveal(page);
  await passIfNeeded(page);
  await expect(page.locator(`#board [data-unit-name="${placed}"]`)).toHaveCount(1);
});

test("watch eager vs random reaches outcome at max speed", async ({ page }) => {
  test.setTimeout(60_000);
  await boot(page);
  await page.locator("#modeSelect").selectOption("watch");
  await page.locator("#policyASelect").selectOption("eager");
  await page.locator("#policyBSelect").selectOption("random");
  await page.locator("#watchSpeed").evaluate((el) => {
    const input = el as HTMLInputElement;
    input.value = "10";
  });
  await page.locator("#seedInput").fill("3");
  await page.locator("#startBtn").click();
  await expect(page.locator("#outcomeScreen")).toBeVisible({ timeout: 60_000 });
});

test("save game, reload, scrub to round 2, play from here", async ({ page }) => {
  await boot(page);
  await page.locator("#modeSelect").selectOption("hotseat");
  await page.locator("#seedInput").fill("4");
  await page.locator("#startBtn").click();
  await keepAll(page);
  await keepAll(page);
  await emptyRoundHotseat(page);
  await emptyRoundHotseat(page);
  await passIfNeeded(page);
  await expect(page.locator("#roundNumber")).toHaveText("3");
  const [download] = await Promise.all([page.waitForEvent("download"), page.locator("#saveGameBtn").click()]);
  const file = await download.path();
  expect(file).toBeTruthy();
  await page.reload();
  await expect(page.locator("#engineVersion")).not.toHaveText("…", { timeout: 30_000 });
  await expect(page.locator("#startScreen")).toBeVisible({ timeout: 30_000 });
  await page.locator("#loadInput").setInputFiles(file!);
  await expect(page.locator("#replayScreen")).toBeVisible();
  await page.locator("#roundScrubber").evaluate((el) => {
    const input = el as HTMLInputElement;
    input.value = "2";
    input.dispatchEvent(new Event("input", { bubbles: true }));
  });
  await expect(page.locator("#scrubRound")).toHaveText("2");
  await page.locator("#playFromHereBtn").click();
  await expect(page.locator("#roundNumber")).toHaveText("2");
  await passIfNeeded(page);
  await expect(page.locator("#roundNumber")).toHaveText("2");
  await expect(page.locator("#readyBtn")).toBeVisible();
});

test("start screen deck buttons stay within the panel at 1366x768", async ({ page }) => {
  await page.setViewportSize({ width: 1366, height: 768 });
  await boot(page);
  const panel = await page.locator("#startScreen").boundingBox();
  expect(panel).toBeTruthy();
  for (const sel of ["#deckAOpen", "#deckBOpen", "#deckInfoSelect"]) {
    const box = await page.locator(sel).boundingBox();
    expect(box, sel).toBeTruthy();
    expect(box!.x + box!.width, sel).toBeLessThanOrEqual(panel!.x + panel!.width + 1);
  }
});

test("start screen defaults to play vs bot with policy fields visible", async ({ page }) => {
  await boot(page);
  await expect(page.locator("#modeSelect")).toHaveValue("vs-bot");
  await expect(page.locator("#vsBotFields")).toBeVisible();
  await expect(page.locator("#watchFields")).toBeHidden();
  await expect(page.locator("#vsBotPolicy")).toHaveValue("strongest");
  await page.locator("#humanSideSelect").selectOption("a");
  await page.locator("#vsBotPolicy").selectOption("eager");
  await page.locator("#seedInput").fill("3");
  await page.locator("#startBtn").click();
  await keepAll(page);
  await passIfNeeded(page);
  await expect(page.locator("#readyBtn")).toBeVisible({ timeout: 30_000 });
  await expect(page.locator("#modeLabel")).toHaveText("vs-bot, closed lists");
});

test("decklist mode select defaults to closed and travels in bot worker requests", async ({ page }) => {
  await page.addInitScript(() => {
    type BotPost = { kind?: string; deckInfo?: string };
    const recorded: BotPost[] = [];
    (window as unknown as { __botWorkerPosts: BotPost[] }).__botWorkerPosts = recorded;
    const orig = Worker.prototype.postMessage;
    Worker.prototype.postMessage = function (message: BotPost, transfer?: Transferable[]) {
      if (message && (message.kind === "mulligan" || message.kind === "plan")) {
        recorded.push(message);
      }
      return orig.call(this, message as never, transfer as never);
    };
  });
  const workerPosts = () =>
    page.evaluate(
      () =>
        (window as unknown as { __botWorkerPosts: { kind: string; deckInfo: string }[] }).__botWorkerPosts ??
        [],
    );
  const deckInfos = () => workerPosts().then((msgs) => msgs.map((m) => m.deckInfo));

  await boot(page);
  await expect(page.locator("#deckInfoSelect")).toHaveValue("closed");
  await expect(page.locator("#deckInfoLabel")).toBeVisible();
  await page.locator("#modeSelect").selectOption("hotseat");
  await expect(page.locator("#deckInfoLabel")).toBeHidden();
  await expect(page.locator("#deckInfoSelect")).toBeHidden();
  await page.locator("#modeSelect").selectOption("watch");
  await expect(page.locator("#deckInfoLabel")).toBeVisible();
  await expect(page.locator("#deckInfoSelect option[value='closed']")).toHaveText(
    /Closed \(bots guess each other's list\)/,
  );

  const startVsBot = async (): Promise<void> => {
    await page.locator("#modeSelect").selectOption("vs-bot");
    await page.locator("#humanSideSelect").selectOption("a");
    await page.locator("#vsBotPolicy").selectOption("eager");
    await page.locator("#seedInput").fill("3");
    await page.locator("#startBtn").click();
    await keepAll(page);
    await passIfNeeded(page);
    await expect(page.locator("#readyBtn")).toBeVisible({ timeout: 30_000 });
  };

  await startVsBot();
  await expect.poll(async () => (await deckInfos()).length).toBeGreaterThan(0);
  expect((await deckInfos()).every((d) => d === "closed")).toBeTruthy();

  await page.reload();
  await expect(page.locator("#startScreen")).toBeVisible({ timeout: 30_000 });
  await expect(page.locator("#deckInfoSelect")).toHaveValue("closed");
  await page.locator("#deckInfoSelect").selectOption("open");
  await expect(page.locator("#deckInfoSelect")).toHaveValue("open");
  await startVsBot();
  await expect.poll(async () => (await deckInfos()).some((d) => d === "open"), { timeout: 30_000 }).toBeTruthy();
  const beforePlan = (await workerPosts()).length;
  await page.locator("#readyBtn").click();
  await expect(page.locator("#revealBar")).toBeVisible({ timeout: 15_000 });
  await expect(page.locator("#modeLabel")).toHaveText("vs-bot, open lists");
  await skipReveal(page);
  await expect.poll(async () => (await workerPosts()).length).toBeGreaterThan(beforePlan);
  expect((await deckInfos()).every((d) => d === "open")).toBeTruthy();
  await expect(page.locator("#undoRoundBtn")).toBeVisible();
  const beforeUndo = (await workerPosts()).length;
  await page.locator("#undoRoundBtn").click();
  await expect(page.locator("#readyBtn")).toBeVisible({ timeout: 15_000 });
  await page.locator("#readyBtn").click();
  await expect.poll(async () => (await workerPosts()).length).toBeGreaterThan(beforeUndo);
  expect((await deckInfos()).every((d) => d === "open")).toBeTruthy();
});

test("play vs bot defaults to strongest and completes two rounds", async ({ page }) => {
  test.setTimeout(180_000);
  page.on("pageerror", (e) => console.log(`pageerror: ${e.message}`));
  await boot(page);
  await expect(page.locator("#modeSelect")).toHaveValue("vs-bot");
  await expect(page.locator("#vsBotPolicy")).toHaveValue("strongest");
  await page.screenshot({ path: "/opt/cursor/artifacts/vs-bot-strongest-select.png" });
  await page.locator("#humanSideSelect").selectOption("a");
  await page.locator("#seedInput").fill("5");
  await page.locator("#startBtn").click();
  await keepAll(page);
  const thinking = page.locator("#botThinking");
  const roundTimes: number[] = [];
  for (let i = 0; i < 2; i++) {
    await expect(page.locator("#readyBtn")).toBeVisible({ timeout: 90_000 });
    const t0 = Date.now();
    if (await thinking.isVisible()) {
      await expect(page.locator("#bottomHand")).toBeVisible();
      const tipCard = page.locator("#bottomHand button.card[data-text]").first();
      if (await tipCard.count()) {
        await tipCard.hover();
      }
      if (i === 0) {
        await page.screenshot({ path: "/opt/cursor/artifacts/vs-bot-strongest-thinking.png" });
      }
      await expect(thinking).toBeHidden({ timeout: 90_000 });
      roundTimes.push(Date.now() - t0);
    }
    await page.locator("#readyBtn").click();
    await expect(thinking).toBeHidden({ timeout: 90_000 });
    await expect(page.locator("#revealSkip")).toBeEnabled({ timeout: 60_000 });
    await skipReveal(page);
  }
  await expect(page.locator("#roundNumber")).toHaveText("3");
  const samples = await page.evaluate(() => {
    const g = (
      window as unknown as { __kestrel: { game: { botPlan: (p: string, s: number, seed: number) => string } } }
    ).__kestrel.game;
    const ms: number[] = [];
    for (let i = 0; i < 4; i++) {
      const t0 = performance.now();
      g.botPlan("strongest", 0, 4242 + i * 17);
      ms.push(performance.now() - t0);
    }
    ms.sort((a, b) => a - b);
    return { n: ms.length, median: ms[Math.floor(ms.length / 2)]!, max: ms[ms.length - 1]!, samples: ms };
  });
  console.log(
    `browser botPlan(strongest): n=${samples.n} median ${samples.median.toFixed(2)} ms, max ${samples.max.toFixed(2)} ms samples=${JSON.stringify(samples.samples)} worker-think ${JSON.stringify(roundTimes)}`,
  );
  expect(samples.max).toBeLessThan(60_000);
});

test("play vs bot: three empty human plans, bot hand stays hidden", async ({ page }) => {
  await boot(page);
  await page.locator("#modeSelect").selectOption("vs-bot");
  await page.locator("#humanSideSelect").selectOption("a");
  await page.locator("#vsBotPolicy").selectOption("eager");
  await expect(page.locator("#showBotHandToggle")).not.toBeChecked();
  await page.locator("#seedInput").fill("5");
  await page.locator("#startBtn").click();
  await keepAll(page);
  for (let i = 0; i < 3; i++) {
    await expect(page.locator("#readyBtn")).toBeVisible({ timeout: 10_000 });
    await page.locator("#readyBtn").click();
    await skipReveal(page);
  }
  await expect(page.locator("#topHand [data-card-name]")).toHaveCount(0);
  await expect(page.locator("#topHand .card.back").first()).toBeVisible();
});

test("play vs bot: bot hand stays hidden during reveal", async ({ page }) => {
  await boot(page);
  await page.locator("#modeSelect").selectOption("vs-bot");
  await page.locator("#humanSideSelect").selectOption("a");
  await page.locator("#vsBotPolicy").selectOption("eager");
  await expect(page.locator("#showBotHandToggle")).not.toBeChecked();
  await page.locator("#seedInput").fill("5");
  await page.locator("#startBtn").click();
  await keepAll(page);
  await expect(page.locator("#readyBtn")).toBeVisible({ timeout: 10_000 });
  await page.locator("#readyBtn").click();
  await expect(page.locator("#revealBar")).toBeVisible({ timeout: 10_000 });
  await expect(page.locator("#topHand [data-card-name]")).toHaveCount(0);
});

test("hot-seat: both hands face-down during reveal", async ({ page }) => {
  await boot(page);
  await page.locator("#modeSelect").selectOption("hotseat");
  await page.locator("#seedInput").fill("1");
  await page.locator("#startBtn").click();
  await keepAll(page);
  await keepAll(page);
  await readyEmpty(page);
  await readyEmpty(page);
  await expect(page.locator("#revealBar")).toBeVisible({ timeout: 10_000 });
  await expect(page.locator("#bottomHand [data-card-name]")).toHaveCount(0);
});

test("play vs bot matrix: three unit rounds, thinking, hidden bot hand", async ({ page }) => {
  test.setTimeout(90_000);
  await boot(page);
  await page.locator("#modeSelect").selectOption("vs-bot");
  await page.locator("#humanSideSelect").selectOption("a");
  await page.locator("#vsBotPolicy").selectOption("matrix");
  await expect(page.locator("#showBotHandToggle")).not.toBeChecked();
  await page.locator("#seedInput").fill("8");
  await page.locator("#startBtn").click();
  await keepAll(page);
  const thinking = page.locator("#botThinking");
  await expect(thinking).toBeVisible({ timeout: 15_000 });
  for (let i = 0; i < 3; i++) {
    await expect(page.locator("#readyBtn")).toBeVisible({ timeout: 30_000 });
    if (i > 0) await expect(thinking).toBeVisible({ timeout: 15_000 });
    await playFirstLegalUnit(page);
    await page.locator("#readyBtn").click();
    await expect(thinking).toBeHidden({ timeout: 60_000 });
    await skipReveal(page);
  }
  await expect(page.locator("#topHand [data-card-name]")).toHaveCount(0);
  await expect(page.locator("#topHand .card.back").first()).toBeVisible();
  const ms = await page.evaluate(() => {
    const g = (
      window as unknown as { __kestrel: { game: { botPlan: (p: string, s: number, seed: number) => string } } }
    ).__kestrel.game;
    const t0 = performance.now();
    g.botPlan("matrix", 0, 4242);
    return performance.now() - t0;
  });
  console.log(`browser botPlan(matrix) ${ms.toFixed(2)} ms`);
});

test("watch strongest vs matrix (defaults) reaches outcome at max speed", async ({ page }) => {
  // Live strongest (oppm=100,omown=1) can spend ~15–20 s per round on a 4-core
  // host; a full game then exceeds the old 5-minute cap.
  test.setTimeout(600_000);
  const logs: string[] = [];
  page.on("console", (msg) => logs.push(msg.text()));
  await boot(page);
  await page.locator("#modeSelect").selectOption("watch");
  await expect(page.locator("#policyASelect")).toHaveValue("strongest");
  await expect(page.locator("#policyBSelect")).toHaveValue("matrix");
  await page.locator("#watchSpeed").evaluate((el) => {
    const input = el as HTMLInputElement;
    input.value = "10";
  });
  await page.locator("#seedInput").fill("9");
  await page.locator("#startBtn").click();
  await expect(page.locator("#outcomeScreen")).toBeVisible({ timeout: 600_000 });
  const search = logs.filter((l) => l.includes("kestrel search:"));
  console.log(search.join("\n") || "(no search log)");
});

test("watch matrix vs greedy reaches outcome at max speed", async ({ page }) => {
  test.setTimeout(120_000);
  await boot(page);
  await page.locator("#modeSelect").selectOption("watch");
  await page.locator("#policyASelect").selectOption("matrix");
  await page.locator("#policyBSelect").selectOption("greedy");
  await page.locator("#watchSpeed").evaluate((el) => {
    const input = el as HTMLInputElement;
    input.value = "10";
  });
  await page.locator("#seedInput").fill("9");
  await page.locator("#startBtn").click();
  await expect(page.locator("#outcomeScreen")).toBeVisible({ timeout: 120_000 });
});

test("planning layout fits 1366x768 without page scroll", async ({ page }) => {
  await page.setViewportSize({ width: 1366, height: 768 });
  await boot(page);
  await page.locator("#modeSelect").selectOption("vs-bot");
  await page.locator("#humanSideSelect").selectOption("a");
  await page.locator("#vsBotPolicy").selectOption("greedy");
  await page.locator("#seedInput").fill("10");
  await page.locator("#startBtn").click();
  await keepAll(page);
  await expect(page.locator("#readyBtn")).toBeVisible({ timeout: 20_000 });
  await expect(page.locator("#board")).toBeVisible();
  await expect(page.locator("#bottomHand")).toBeVisible();
  const metrics = await page.evaluate(() => {
    const se = document.scrollingElement!;
    const board = document.getElementById("board")!.getBoundingClientRect();
    const hand = document.getElementById("bottomHand")!.getBoundingClientRect();
    return {
      scrollHeight: se.scrollHeight,
      innerHeight: window.innerHeight,
      boardTop: board.top,
      boardBottom: board.bottom,
      handTop: hand.top,
      handBottom: hand.bottom,
    };
  });
  expect(metrics.scrollHeight).toBeLessThanOrEqual(metrics.innerHeight + 1);
  expect(metrics.boardTop).toBeGreaterThanOrEqual(-1);
  expect(metrics.boardBottom).toBeLessThanOrEqual(metrics.innerHeight + 1);
  expect(metrics.handTop).toBeGreaterThanOrEqual(-1);
  expect(metrics.handBottom).toBeLessThanOrEqual(metrics.innerHeight + 1);
});

test("sidebar mana drops by the played card's cost and returns on undo", async ({ page }) => {
  await boot(page);
  await page.locator("#modeSelect").selectOption("hotseat");
  await page.locator("#seedInput").fill("2");
  await page.locator("#startBtn").click();
  await keepAll(page);
  await keepAll(page);
  await passIfNeeded(page);
  await expect(page.locator("#readyBtn")).toBeVisible();
  const before = (await page.locator("#planMana").textContent())?.trim() ?? "";
  const start = Number(before.split("/")[0]);
  expect(start).toBeGreaterThan(0);
  const units = page.locator("#bottomHand button.card[data-kind='unit']:not([disabled])");
  const n = await units.count();
  expect(n).toBeGreaterThan(0);
  let cost = 0;
  let placed = false;
  for (let i = 0; i < n; i++) {
    const card = units.nth(i);
    await card.click();
    const spots = page.locator("#board .space.highlight");
    if ((await spots.count()) === 0) continue;
    cost = Number((await card.locator(".cost-badge").textContent()) ?? "0");
    expect(cost).toBeGreaterThan(0);
    await spots.first().click();
    const choices = page.locator("#choiceRow button");
    if (await choices.count()) await choices.first().click();
    placed = true;
    break;
  }
  expect(placed).toBeTruthy();
  const expected = `${start - cost}/${start}`;
  await expect(page.locator("#planMana")).toHaveText(expected);
  await expect(page.locator("#manaLeft")).toHaveText(expected);
  await page.locator("[data-act='undo-item']").click();
  await expect(page.locator("#planMana")).toHaveText(before);
  await expect(page.locator("#manaLeft")).toHaveText(before);
});

test("hot-seat playback has combat L steps and prev restores barrier HP", async ({ page }) => {
  await boot(page);
  await page.locator("#modeSelect").selectOption("hotseat");
  await page.locator("#seedInput").fill("2");
  await page.locator("#startBtn").click();
  await keepAll(page);
  await keepAll(page);
  await passIfNeeded(page);
  await expect(page.locator("#readyBtn")).toBeVisible();
  await playFirstLegalUnit(page);
  await page.locator("#readyBtn").click();
  await readyEmpty(page);
  await expect(page.locator("#revealBar")).toBeVisible({ timeout: 10_000 });
  const labels = await page.locator("#stepList button").allTextContents();
  expect(labels.some((t) => t.includes("combat L"))).toBeTruthy();
  await page.locator("#revealNext").click();
  const earlierLabel = (await page.locator("#stepLabel").textContent()) ?? "";
  const earlierHp = await page.locator("#board .barrier .hp-readout").allTextContents();
  await page.locator("#revealNext").click();
  await page.locator("#revealPrev").click();
  await expect(page.locator("#stepLabel")).toHaveText(earlierLabel);
  expect(await page.locator("#board .barrier .hp-readout").allTextContents()).toEqual(earlierHp);
});

test("clicking the last step list item jumps there", async ({ page }) => {
  await boot(page);
  await page.locator("#modeSelect").selectOption("hotseat");
  await page.locator("#seedInput").fill("1");
  await page.locator("#startBtn").click();
  await keepAll(page);
  await keepAll(page);
  await readyEmpty(page);
  await readyEmpty(page);
  await expect(page.locator("#revealBar")).toBeVisible({ timeout: 10_000 });
  const items = page.locator("#stepList button");
  const n = await items.count();
  expect(n).toBeGreaterThan(0);
  await items.last().click();
  await expect(page.locator("#stepCounter")).toHaveText(`${n} / ${n}`);
});

test("hot-seat planning shows who reveals first, and the first play banner names them", async ({ page }) => {
  await boot(page);
  await page.locator("#modeSelect").selectOption("hotseat");
  await page.locator("#seedInput").fill("2");
  await page.locator("#startBtn").click();
  await keepAll(page);
  await keepAll(page);
  await passIfNeeded(page);
  await expect(page.locator("#readyBtn")).toBeVisible();
  const pri = ((await page.locator("#priorityPlayer").textContent()) ?? "").trim();
  expect(pri === "A" || pri === "B").toBeTruthy();
  await expect(page.locator("#revealOrderHeader")).toContainText(`Round 1: ${pri} reveals first`);
  if (pri === "A") {
    await expect(page.locator("#bottomRevealOrder")).toHaveText("Reveals first this round");
    await expect(page.locator("#topRevealOrder")).toHaveText("Reveals second");
  } else {
    await expect(page.locator("#bottomRevealOrder")).toHaveText("Reveals second");
    await expect(page.locator("#topRevealOrder")).toHaveText("Reveals first this round");
  }
  await playFirstLegalUnit(page);
  await page.locator("#readyBtn").click();
  await readyEmpty(page);
  await expect(page.locator("#revealBar")).toBeVisible({ timeout: 10_000 });
  await expect(page.locator("#stepLabel")).toContainText("placed face-down");
  await expect(page.locator("#stepList .step-divider").first()).toContainText(`${pri} reveals first`);
  await page.locator("#revealNext").click();
  await expect(page.locator("#revealBanner")).toContainText(`${pri} reveals first`);
});

function boxClose(
  a: { x: number; y: number; width: number; height: number },
  b: { x: number; y: number; width: number; height: number },
): void {
  expect(Math.abs(a.x - b.x)).toBeLessThanOrEqual(1);
  expect(Math.abs(a.y - b.y)).toBeLessThanOrEqual(1);
  expect(Math.abs(a.width - b.width)).toBeLessThanOrEqual(1);
  expect(Math.abs(a.height - b.height)).toBeLessThanOrEqual(1);
}

test("reveal Prev and Next stay put while stepping through a round", async ({ page }) => {
  await boot(page);
  await page.locator("#modeSelect").selectOption("hotseat");
  await page.locator("#seedInput").fill("2");
  await page.locator("#startBtn").click();
  await keepAll(page);
  await keepAll(page);
  await passIfNeeded(page);
  await expect(page.locator("#readyBtn")).toBeVisible();
  await playFirstLegalUnit(page);
  await page.locator("#readyBtn").click();
  await readyEmpty(page);
  await expect(page.locator("#revealBar")).toBeVisible({ timeout: 10_000 });
  await expect(page.locator("#revealNext")).toBeVisible();
  const n = await page.locator("#stepList button").count();
  expect(n).toBeGreaterThan(1);
  const next0 = await page.locator("#revealNext").boundingBox();
  const prev0 = await page.locator("#revealPrev").boundingBox();
  expect(next0).toBeTruthy();
  expect(prev0).toBeTruthy();
  for (let i = 1; i < n; i++) {
    await page.locator("#revealNext").click();
    await expect(page.locator("#revealBar")).toBeVisible();
    const next = await page.locator("#revealNext").boundingBox();
    const prev = await page.locator("#revealPrev").boundingBox();
    expect(next).toBeTruthy();
    expect(prev).toBeTruthy();
    boxClose(next!, next0!);
    boxClose(prev!, prev0!);
  }
});

test("hand-card tooltip stays fully inside the 1366x768 viewport", async ({ page }) => {
  await page.setViewportSize({ width: 1366, height: 768 });
  await boot(page);
  await page.locator("#modeSelect").selectOption("hotseat");
  await page.locator("#seedInput").fill("2");
  await page.locator("#startBtn").click();
  await keepAll(page);
  await keepAll(page);
  await passIfNeeded(page);
  await expect(page.locator("#readyBtn")).toBeVisible();
  const last = page.locator("#bottomHand button.card[data-text]").last();
  await expect(last).toBeVisible();
  await last.hover();
  const tip = page.locator("#cardTip");
  await expect(tip).toBeVisible();
  await expect(tip).not.toHaveText("");
  const vp = await page.evaluate(() => ({ w: window.innerWidth, h: window.innerHeight }));
  await expect
    .poll(async () => {
      const box = await tip.boundingBox();
      if (!box) return false;
      return (
        box.x >= -1 &&
        box.y >= -1 &&
        box.x + box.width <= vp.w + 1 &&
        box.y + box.height <= vp.h + 1 &&
        ((await tip.textContent()) ?? "").trim().length > 0
      );
    })
    .toBeTruthy();
});

test("card art loads for a known id and falls back to the plain design on 404", async ({ page }) => {
  await boot(page);
  await page.locator("#modeSelect").selectOption("hotseat");
  await page.locator("#seedInput").fill("2");
  await page.locator("#startBtn").click();
  await keepAll(page);
  await keepAll(page);
  await passIfNeeded(page);
  await expect(page.locator("#readyBtn")).toBeVisible();
  const expected = artUrl(ART_OK_ID);
  const withArt = page.locator(`#bottomHand button.card[data-card-id="${ART_OK_ID}"]`);
  await expect(withArt.first()).toBeVisible();
  await expect(withArt.first().locator("img.card-art")).toHaveAttribute("src", expected);
  await expect
    .poll(async () => {
      const srcs = await page.locator("#bottomHand img.card-art").evaluateAll((imgs) =>
        imgs.map((i) => (i as HTMLImageElement).getAttribute("src") ?? ""),
      );
      return srcs.length > 0 && srcs.every((s) => s === expected);
    })
    .toBeTruthy();
  const plain = page.locator("#bottomHand button.card").filter({ hasNot: page.locator("img.card-art") });
  await expect(plain.first()).toBeVisible();
  await expect(plain.first().locator("img")).toHaveCount(0);
});

function parseRgb(css: string): [number, number, number] {
  const m = /rgba?\(\s*([\d.]+)\s*,\s*([\d.]+)\s*,\s*([\d.]+)/.exec(css);
  expect(m).toBeTruthy();
  return [Number(m![1]), Number(m![2]), Number(m![3])];
}

function channelLinear(c: number): number {
  const x = c / 255;
  return x <= 0.03928 ? x / 12.92 : ((x + 0.055) / 1.055) ** 2.4;
}

function relativeLuminance(rgb: [number, number, number]): number {
  const [r, g, b] = rgb.map(channelLinear);
  return 0.2126 * r! + 0.7152 * g! + 0.0722 * b!;
}

function wcagContrast(fg: string, bg: string): number {
  const l1 = relativeLuminance(parseRgb(fg));
  const l2 = relativeLuminance(parseRgb(bg));
  const lighter = Math.max(l1, l2);
  const darker = Math.min(l1, l2);
  return (lighter + 0.05) / (darker + 0.05);
}

async function expectStartFormContrast(page: import("@playwright/test").Page, colorScheme: "light" | "dark"): Promise<void> {
  await page.emulateMedia({ colorScheme });
  await boot(page);
  await page.locator("#modeSelect").selectOption("watch");
  await expect(page.locator("#watchFields")).toBeVisible();
  const probes = ["#startScreen select", "#seedInput"];
  for (const sel of probes) {
    const loc = page.locator(sel);
    const n = await loc.count();
    for (let i = 0; i < n; i++) {
      const el = loc.nth(i);
      const { color, backgroundColor } = await el.evaluate((node) => {
        const s = getComputedStyle(node);
        return { color: s.color, backgroundColor: s.backgroundColor };
      });
      const ratio = wcagContrast(color, backgroundColor);
      expect(ratio, `${colorScheme} ${sel}[${i}] ${color} on ${backgroundColor}`).toBeGreaterThanOrEqual(4.5);
    }
  }
}

test("start screen selects and seed input meet WCAG text contrast in light and dark color schemes", async ({ page }) => {
  await expectStartFormContrast(page, "light");
  await expectStartFormContrast(page, "dark");
});

async function hoverCardTip(page: import("@playwright/test").Page, cardId: string): Promise<void> {
  const card = page.locator(`[data-card-id="${cardId}"]`).first();
  await expect(card).toBeVisible({ timeout: 10_000 });
  await card.hover();
  const tip = page.locator("#cardTip");
  await expect(tip).toBeVisible();
  await expect(tip.locator(".tip-header")).toBeVisible();
}

test("start screen lists Christmas Clash top 8 decks and can start a hot-seat game with them", async ({ page }) => {
  await boot(page);
  for (const id of ["#deckASelect", "#deckBSelect"] as const) {
    const group = page.locator(`${id} optgroup[label='Christmas Clash top 8']`);
    await expect(group).toBeAttached();
    const options = group.locator("option");
    await expect(options).toHaveCount(14);
    await expect(options.nth(0)).toHaveText("stefsot Legion (Christmas Clash 1st)");
    await expect(options.nth(1)).toHaveText("stefsot / Emi Pigs (Christmas Clash 1st, 4th)");
  }
  await page.locator("#deckASelect").selectOption("clash-1-stefsot-legion.json");
  await page.locator("#deckBSelect").selectOption("clash-1-stefsot-pigs.json");
  await page.locator("#modeSelect").selectOption("hotseat");
  await page.locator("#seedInput").fill("1");
  await page.locator("#startBtn").click();
  await keepAll(page);
  await keepAll(page);
  await passIfNeeded(page);
  await expect(page.locator("#table")).toBeVisible();
  await expect(page.locator("#readyBtn")).toBeVisible();
});

test("start screen defaults to King Arthur vs Three Pigs and can start with a meta deck", async ({ page }) => {
  await boot(page);
  await expect(page.locator("#deckASelect")).toHaveValue("king-arthur.json");
  await expect(page.locator("#deckBSelect")).toHaveValue("three-pigs.json");
  await expect(page.locator("#deckASelect option:checked")).toHaveText(/King of Value Trade/);
  await expect(page.locator("#deckBSelect option:checked")).toHaveText(/3 Pigs Mid Range/);
  const meta = page.locator("#deckBSelect optgroup[label='Meta decks'] option").first();
  await expect(meta).toBeAttached();
  const metaFile = await meta.getAttribute("value");
  expect(metaFile).toBeTruthy();
  await page.locator("#deckBSelect").selectOption(metaFile!);
  await expect(page.locator("#deckBSelect")).toHaveValue(metaFile!);
  await page.locator("#modeSelect").selectOption("hotseat");
  await page.locator("#seedInput").fill("1");
  await page.locator("#startBtn").click();
  await keepAll(page);
  await keepAll(page);
  await passIfNeeded(page);
  await expect(page.locator("#table")).toBeVisible();
  await expect(page.locator("#readyBtn")).toBeVisible();
});

test("card tooltips show alignment (Good / Evil)", async ({ page }) => {
  await boot(page);
  await page.locator("#modeSelect").selectOption("hotseat");
  await page.locator("#deckASelect").selectOption("three-pigs.json");
  await page.locator("#deckBSelect").selectOption("three-pigs.json");
  await page.locator("#seedInput").fill("26");
  await page.locator("#startBtn").click();
  await keepAll(page);
  await keepAll(page);
  await passIfNeeded(page);
  await expect(page.locator("#readyBtn")).toBeVisible({ timeout: 10_000 });
  await hoverCardTip(page, "rumple");
  await expect(page.locator("#cardTip")).toContainText("Evil");
  await expect(page.locator("#cardTip .tip-header")).toContainText("Unit");
  await hoverCardTip(page, "bagheera");
  await expect(page.locator("#cardTip")).toContainText("Good");
});

test("vs-bot history: round selector, cross-round prev, back restores plan", async ({ page }) => {
  test.setTimeout(90_000);
  await boot(page);
  await page.locator("#modeSelect").selectOption("vs-bot");
  await page.locator("#humanSideSelect").selectOption("a");
  await page.locator("#vsBotPolicy").selectOption("eager");
  await page.locator("#seedInput").fill("5");
  await page.locator("#startBtn").click();
  await keepAll(page);
  for (let i = 0; i < 3; i++) {
    await expect(page.locator("#readyBtn")).toBeVisible({ timeout: 15_000 });
    await page.locator("#readyBtn").click();
    await skipReveal(page);
  }
  await expect(page.locator("#roundNumber")).toHaveText("4");
  const hpRound3 = await page.locator("#board .barrier .hp-readout").allTextContents();
  await expect(page.locator("#readyBtn")).toBeVisible({ timeout: 15_000 });
  await page.locator("#readyBtn").click();
  await skipReveal(page);
  await expect(page.locator("#roundNumber")).toHaveText("5");
  await expect(page.locator("#readyBtn")).toBeVisible({ timeout: 15_000 });
  await playFirstLegalUnit(page);
  const pending = (await page.locator("#planList").textContent()) ?? "";
  expect(pending).not.toMatch(/Plan is empty/);
  await page.locator("#historyBtn").click();
  await expect(page.locator("#historyRoundRow")).toBeVisible();
  await expect(page.locator("#historyRoundSelect option")).toHaveText(["Round 1", "Round 2", "Round 3", "Round 4"]);
  await expect(page.locator("#historyRoundSelect")).toHaveValue("3");
  await page.locator("#stepList button").first().click();
  await page.locator("#revealPrev").click();
  await expect(page.locator("#historyRoundSelect")).toHaveValue("2");
  await expect(page.locator("#stepList .step-divider").first()).toContainText("Round 3");
  expect(await page.locator("#board .barrier .hp-readout").allTextContents()).toEqual(hpRound3);
  await page.locator("#historyBackBtn").click();
  await expect(page.locator("#roundNumber")).toHaveText("5");
  await expect(page.locator("#readyBtn")).toBeVisible();
  await expect(page.locator("#planList")).toHaveText(pending);
});

test("hot-seat history views keep both hands face-down", async ({ page }) => {
  await boot(page);
  await page.locator("#modeSelect").selectOption("hotseat");
  await page.locator("#seedInput").fill("1");
  await page.locator("#startBtn").click();
  await keepAll(page);
  await keepAll(page);
  await emptyRoundHotseat(page);
  await passIfNeeded(page);
  await expect(page.locator("#readyBtn")).toBeVisible();
  await page.locator("#historyBtn").click();
  await expect(page.locator("#historyRoundRow")).toBeVisible();
  await expect(page.locator("#topHand [data-card-name]")).toHaveCount(0);
  await expect(page.locator("#bottomHand [data-card-name]")).toHaveCount(0);
});

test("undo round removes the last round from History", async ({ page }) => {
  await boot(page);
  await page.locator("#modeSelect").selectOption("hotseat");
  await page.locator("#seedInput").fill("1");
  await page.locator("#startBtn").click();
  await keepAll(page);
  await keepAll(page);
  await emptyRoundHotseat(page);
  await emptyRoundHotseat(page);
  await passIfNeeded(page);
  await expect(page.locator("#roundNumber")).toHaveText("3");
  await page.locator("#historyBtn").click();
  await expect(page.locator("#historyRoundSelect option")).toHaveText(["Round 1", "Round 2"]);
  await page.locator("#historyBackBtn").click();
  await page.locator("#undoRoundBtn").click();
  await passIfNeeded(page);
  await expect(page.locator("#roundNumber")).toHaveText("2");
  await page.locator("#historyBtn").click();
  await expect(page.locator("#historyRoundSelect option")).toHaveText(["Round 1"]);
});

test("second copy of a hand card is playable on its own", async ({ page }) => {
  await boot(page);
  await page.locator("#modeSelect").selectOption("hotseat");
  await page.locator("#deckASelect").selectOption("three-pigs.json");
  await page.locator("#deckBSelect").selectOption("king-arthur.json");
  await page.locator("#seedInput").fill(DUP_UNIT_SEED);
  await page.locator("#startBtn").click();
  await keepAll(page);
  await keepAll(page);
  await passIfNeeded(page);
  await expect(page.locator("#readyBtn")).toBeVisible();
  const { cardId, secondUid } = await duplicateUnitInHand(page);
  const copies = page.locator(`#bottomHand button.card[data-card-id="${cardId}"]`);
  await expect(copies).toHaveCount(2);
  const second = page.locator(`#bottomHand button.card[data-uid="${secondUid}"]`);
  await expect(second).toBeVisible();
  await second.click();
  await expect(second).toHaveClass(/highlight/);
  await expect(page.locator("#board .space.highlight")).not.toHaveCount(0);
  await page.locator("#board .space.highlight").first().click();
  const choices = page.locator("#choiceRow button");
  if (await choices.count()) await choices.first().click();
  await expect(page.locator(`#planList [data-hand-uid="${secondUid}"]`)).toBeVisible();
  await expect(second).toBeDisabled();
});
