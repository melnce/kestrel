import { expect, test, type Page, type Route } from "@playwright/test";
import {
  boot,
  emptyRoundHotseat,
  keepAll,
  passIfNeeded,
  readyEmpty,
  skipReveal,
} from "./helpers.ts";

type Envelope = {
  v: number;
  id: string;
  startedAt: string | null;
  savedAt: string;
  mode: string;
  status: "finished" | "abandoned";
  outcome: unknown;
  rounds: number;
  seed: number;
  humanSide: string | null;
  botSide: string | null;
  botPolicy: string | null;
  deckInfo: string | null;
  undoCount: number | null;
  startedFrom: string | null;
  showBotHandUsed: boolean | null;
  engineVersion: string;
  record: { rounds: unknown[] };
};

async function enableUploadUrl(page: Page): Promise<void> {
  await page.addInitScript(() => {
    localStorage.setItem("kestrel.uploadUrl", "/api/games");
  });
}

async function interceptPosts(
  page: Page,
  opts?: { failFirst?: boolean; statusForId?: Record<string, number> },
): Promise<{ posts: Envelope[]; statusCodes: number[] }> {
  const posts: Envelope[] = [];
  const statusCodes: number[] = [];
  let seen = 0;
  await page.route("**/api/games", async (route: Route) => {
    const req = route.request();
    if (req.method() !== "POST") {
      await route.fulfill({ status: 404, body: "no" });
      return;
    }
    seen += 1;
    const body = JSON.parse(req.postData() ?? "null") as Envelope;
    posts.push(body);
    const byId = opts?.statusForId?.[body.id];
    const fail = Boolean(opts?.failFirst) && seen === 1;
    const status = byId ?? (fail ? 500 : 200);
    statusCodes.push(status);
    await route.fulfill({
      status,
      contentType: "application/json",
      headers: { "Cache-Control": "no-store" },
      body: status >= 400 ? JSON.stringify({ error: "nope" }) : JSON.stringify({ ok: true, id: body.id }),
    });
  });
  return { posts, statusCodes };
}

async function startVsBot(
  page: Page,
  opts: {
    seed: string;
    policy: string;
    side: "a" | "b";
    deckInfo: "open" | "closed";
    deckA: string;
    deckB: string;
  },
): Promise<void> {
  await page.locator("#modeSelect").selectOption("vs-bot");
  await page.locator("#humanSideSelect").selectOption(opts.side);
  await page.locator("#vsBotPolicy").selectOption(opts.policy);
  await page.locator("#deckInfoSelect").selectOption(opts.deckInfo);
  await page.locator("#deckASelect").selectOption(opts.deckA);
  await page.locator("#deckBSelect").selectOption(opts.deckB);
  await page.locator("#seedInput").fill(opts.seed);
  await page.locator("#startBtn").click();
  await keepAll(page);
  await passIfNeeded(page);
  await expect(page.locator("#readyBtn")).toBeVisible({ timeout: 30_000 });
}

async function playVsBotRound(page: Page): Promise<void> {
  await readyEmpty(page);
  await expect(page.locator("#botThinking")).toBeHidden({ timeout: 60_000 });
  const outcome = page.locator("#outcomeScreen");
  const skip = page.locator("#revealSkip");
  await expect.poll(async () => (await outcome.isVisible()) || (await skip.isEnabled()), { timeout: 30_000 }).toBe(true);
  if (await outcome.isVisible()) return;
  await skip.click();
  await passIfNeeded(page);
}

async function godPhase(page: Page): Promise<string> {
  return page.evaluate(() => {
    const k = (window as unknown as { __kestrel: { view: (v: number) => { phase: string } } }).__kestrel;
    return k.view(-1).phase;
  });
}

async function playUntilLastReveal(page: Page): Promise<void> {
  for (let i = 0; i < 40; i++) {
    await expect(page.locator("#outcomeScreen")).toBeHidden();
    if (await page.locator("#keepAllBtn").isVisible()) {
      await page.locator("#keepAllBtn").click();
      await passIfNeeded(page);
      continue;
    }
    if (await page.locator("#revealSkip").isEnabled()) {
      if ((await godPhase(page)) === "Over") return;
      await page.locator("#revealSkip").click();
      await passIfNeeded(page);
      continue;
    }
    if (await page.locator("#readyBtn").isVisible()) {
      await readyEmpty(page);
      await expect(page.locator("#botThinking")).toBeHidden({ timeout: 60_000 });
      continue;
    }
    await page.waitForTimeout(100);
  }
  throw new Error("never reached the last-round reveal");
}

async function playVsBotUntilOutcome(page: Page): Promise<void> {
  for (let i = 0; i < 40; i++) {
    if (await page.locator("#outcomeScreen").isVisible()) return;
    if (await page.locator("#keepAllBtn").isVisible()) {
      await page.locator("#keepAllBtn").click();
      await passIfNeeded(page);
      continue;
    }
    if (await page.locator("#readyBtn").isVisible()) {
      await playVsBotRound(page);
      continue;
    }
    if (await page.locator("#revealSkip").isEnabled()) {
      await page.locator("#revealSkip").click();
      await passIfNeeded(page);
      continue;
    }
    await page.waitForTimeout(100);
  }
  await expect(page.locator("#outcomeScreen")).toBeVisible({ timeout: 5_000 });
}

test("finished vs-bot game posts one envelope; history return and later select changes do not", async ({
  page,
}) => {
  test.setTimeout(240_000);
  await enableUploadUrl(page);
  const { posts } = await interceptPosts(page);
  await boot(page);
  await startVsBot(page, {
    seed: "3",
    policy: "eager",
    side: "a",
    deckInfo: "closed",
    deckA: "king-arthur.json",
    deckB: "three-pigs.json",
  });
  await page.locator("#vsBotPolicy").selectOption("random", { force: true });
  await page.locator("#humanSideSelect").selectOption("b", { force: true });
  await page.locator("#deckInfoSelect").selectOption("open", { force: true });
  await playVsBotUntilOutcome(page);
  await expect(page.locator("#outcomeScreen")).toBeVisible();
  await expect.poll(() => posts.length, { timeout: 15_000 }).toBe(1);
  await expect(page.locator("#uploadStatus")).toHaveText("Game uploaded");
  const env = posts[0]!;
  expect(env.v).toBe(1);
  expect(env.mode).toBe("vs-bot");
  expect(env.status).toBe("finished");
  expect(env.botPolicy).toBe("eager");
  expect(env.humanSide).toBe("a");
  expect(env.botSide).toBe("b");
  expect(env.deckInfo).toBe("closed");
  expect(env.startedFrom).toBe("new");
  expect(env.seed).toBe(3);
  expect(env.id).toMatch(/^[A-Za-z0-9_-]{8,64}$/);
  expect(env.record).toBeTruthy();
  expect(env.rounds).toBe(env.record.rounds.length);
  expect(env.rounds).toBeGreaterThanOrEqual(1);

  await page.locator("#outcomeHistoryBtn").click();
  await expect(page.locator("#historyBackBtn")).toBeVisible();
  await page.locator("#historyBackBtn").click();
  await expect(page.locator("#outcomeScreen")).toBeVisible();
  await expect(page.locator("#uploadStatus")).toHaveText("Game uploaded");
  await page.waitForTimeout(1000);
  expect(posts.length).toBe(1);

  const recent = await page.evaluate(() => JSON.parse(localStorage.getItem("kestrel.recentGames") ?? "[]") as { title: string }[]);
  expect(recent.filter((g) => g.title.startsWith("vs-bot")).length).toBe(1);

  const [download] = await Promise.all([
    page.waitForEvent("download"),
    page.locator("#saveGameOutcomeBtn").click(),
  ]);
  const file = await download.path();
  expect(file).toBeTruthy();
  const fs = await import("node:fs/promises");
  const saved = JSON.parse(await fs.readFile(file!, "utf8")) as {
    meta: { sandbox?: { botPolicy: string; humanSide: string; deckInfo: string; mode: string } };
  };
  expect(saved.meta.sandbox?.mode).toBe("vs-bot");
  expect(saved.meta.sandbox?.botPolicy).toBe("eager");
  expect(saved.meta.sandbox?.humanSide).toBe("a");
  expect(saved.meta.sandbox?.deckInfo).toBe("closed");
});

test("leaving an unfinished vs-bot game posts abandoned", async ({ page }) => {
  test.setTimeout(120_000);
  await enableUploadUrl(page);
  const { posts } = await interceptPosts(page);
  await boot(page);
  await startVsBot(page, {
    seed: "5",
    policy: "eager",
    side: "a",
    deckInfo: "open",
    deckA: "three-pigs.json",
    deckB: "king-arthur.json",
  });
  await playVsBotRound(page);
  await expect(page.locator("#readyBtn")).toBeVisible({ timeout: 20_000 });
  await page.locator("#menuBtn").click();
  await expect(page.locator("#startScreen")).toBeVisible();
  await expect.poll(() => posts.length, { timeout: 15_000 }).toBe(1);
  expect(posts[0]!.status).toBe("abandoned");
  expect(posts[0]!.mode).toBe("vs-bot");
  expect(posts[0]!.botPolicy).toBe("eager");
  expect(posts[0]!.humanSide).toBe("a");
  expect(posts[0]!.deckInfo).toBe("open");
  expect(posts[0]!.rounds).toBeGreaterThanOrEqual(1);
  expect(posts[0]!.startedFrom).toBe("new");
});

test("hot-seat and watch games are never uploaded", async ({ page }) => {
  test.setTimeout(120_000);
  await enableUploadUrl(page);
  const { posts } = await interceptPosts(page);
  await boot(page);

  await page.locator("#modeSelect").selectOption("hotseat");
  await page.locator("#deckASelect").selectOption("king-arthur.json");
  await page.locator("#deckBSelect").selectOption("three-pigs.json");
  await page.locator("#seedInput").fill("4");
  await page.locator("#startBtn").click();
  await keepAll(page);
  await keepAll(page);
  await emptyRoundHotseat(page);
  await passIfNeeded(page);
  await page.evaluate(() => (document.getElementById("menuBtn") as HTMLButtonElement).click());
  await expect(page.locator("#startScreen")).toBeVisible();

  await page.locator("#modeSelect").selectOption("watch");
  await page.locator("#policyASelect").selectOption("eager");
  await page.locator("#policyBSelect").selectOption("random");
  await page.locator("#deckASelect").selectOption("king-arthur.json");
  await page.locator("#deckBSelect").selectOption("three-pigs.json");
  await page.locator("#watchSpeed").evaluate((el) => {
    (el as HTMLInputElement).value = "10";
  });
  await page.locator("#seedInput").fill("3");
  await page.locator("#startBtn").click();
  await expect(page.locator("#watchStepBtn")).toBeVisible({ timeout: 30_000 });
  await expect
    .poll(
      async () => {
        if (await page.locator("#outcomeScreen").isVisible()) return true;
        const round = Number((await page.locator("#roundNumber").textContent()) ?? "0");
        return round >= 2;
      },
      { timeout: 60_000 },
    )
    .toBe(true);
  await page.evaluate(() => (document.getElementById("menuBtn") as HTMLButtonElement).click());
  await expect(page.locator("#startScreen")).toBeVisible();
  await page.waitForTimeout(1500);
  expect(posts.length).toBe(0);
});

test("a 500 upload is queued and sent again on the next page load", async ({ page }) => {
  test.setTimeout(180_000);
  await enableUploadUrl(page);
  const { posts, statusCodes } = await interceptPosts(page, { failFirst: true });
  await boot(page);
  await startVsBot(page, {
    seed: "3",
    policy: "eager",
    side: "a",
    deckInfo: "closed",
    deckA: "king-arthur.json",
    deckB: "three-pigs.json",
  });
  await playVsBotUntilOutcome(page);
  await expect.poll(() => posts.length, { timeout: 15_000 }).toBe(1);
  await expect(page.locator("#uploadStatus")).toHaveText("Upload failed, will retry");
  expect(statusCodes[0]).toBe(500);
  const queued = await page.evaluate(() => localStorage.getItem("kestrel.uploadQueue"));
  expect(queued).toBeTruthy();
  expect(JSON.parse(queued!).length).toBeGreaterThanOrEqual(1);

  await page.reload();
  await expect(page.locator("#engineVersion")).not.toHaveText("…", { timeout: 30_000 });
  await expect.poll(() => posts.length, { timeout: 15_000 }).toBe(2);
  expect(posts[0]!.id).toBe(posts[1]!.id);
  expect(posts[1]!.status).toBe("finished");
  expect(statusCodes[1]).toBe(200);
});

test("backfill uploads seeded vs-bot recent games once", async ({ page }) => {
  test.setTimeout(60_000);
  const recordA = {
    version: 1,
    start: "{}",
    mulligans: [0, 0],
    rounds: [[[], []]],
    meta: { seed: 11 },
  };
  const recordB = {
    version: 1,
    start: "{}",
    mulligans: [0, 0],
    rounds: [[[], []], [[], []]],
    meta: { seed: 12 },
  };
  await page.addInitScript(
    ({ a, b }) => {
      localStorage.setItem("kestrel.uploadUrl", "/api/games");
      localStorage.setItem(
        "kestrel.recentGames",
        JSON.stringify([
          { id: "backfillA", at: 1_700_000_000_000, title: "vs-bot round 2", record: a },
          { id: "backfillDup", at: 1_700_000_000_100, title: "vs-bot round 2", record: a },
          { id: "backfillB", at: 1_700_000_000_200, title: "vs-bot seed 12", record: b },
          {
            id: "hotseatxx",
            at: 1_700_000_000_300,
            title: "hotseat round 1",
            record: { version: 1, start: "{}", mulligans: [0, 0], rounds: [], meta: { seed: 1 } },
          },
        ]),
      );
    },
    { a: recordA, b: recordB },
  );
  const { posts } = await interceptPosts(page);
  await boot(page);
  await expect.poll(() => posts.length, { timeout: 30_000 }).toBe(2);
  const ids = posts.map((p) => p.id).sort();
  expect(ids).toEqual(["backfillA", "backfillB"]);
  for (const env of posts) {
    expect(env.mode).toBe("vs-bot");
    expect(env.status).toBe("abandoned");
    expect(env.humanSide).toBeNull();
    expect(env.botSide).toBeNull();
    expect(env.botPolicy).toBeNull();
    expect(env.deckInfo).toBeNull();
    expect(env.undoCount).toBeNull();
    expect(env.startedFrom).toBeNull();
    expect(env.showBotHandUsed).toBeNull();
    expect(env.startedAt).toBeNull();
  }
  const savedAtA = posts.find((p) => p.id === "backfillA")!.savedAt;
  expect(new Date(savedAtA).getTime()).toBe(1_700_000_000_000);
  const remaining = await page.evaluate(() => JSON.parse(localStorage.getItem("kestrel.recentGames") ?? "[]"));
  expect(remaining).toHaveLength(4);

  await page.reload();
  await expect(page.locator("#engineVersion")).not.toHaveText("…", { timeout: 30_000 });
  await page.waitForTimeout(2000);
  expect(posts.length).toBe(2);
});

test("leaving during the last reveal uploads finished once and saves recent", async ({ page }) => {
  test.setTimeout(180_000);
  await enableUploadUrl(page);
  const { posts } = await interceptPosts(page);
  await boot(page);
  await startVsBot(page, {
    seed: "3",
    policy: "eager",
    side: "a",
    deckInfo: "closed",
    deckA: "king-arthur.json",
    deckB: "three-pigs.json",
  });
  await playUntilLastReveal(page);
  await expect(page.locator("#revealSkip")).toBeEnabled();
  await expect(page.locator("#outcomeScreen")).toBeHidden();
  expect(await godPhase(page)).toBe("Over");
  await page.evaluate(() => (document.getElementById("menuBtn") as HTMLButtonElement).click());
  await expect(page.locator("#startScreen")).toBeVisible();
  await expect.poll(() => posts.length, { timeout: 15_000 }).toBe(1);
  expect(posts[0]!.status).toBe("finished");
  expect(posts[0]!.outcome).not.toBeNull();
  const recent = await page.evaluate(
    () => JSON.parse(localStorage.getItem("kestrel.recentGames") ?? "[]") as { title: string }[],
  );
  expect(recent.filter((g) => g.title.startsWith("vs-bot")).length).toBe(1);
  await page.waitForTimeout(1000);
  expect(posts.length).toBe(1);
});

test("undo after the outcome screen starts a new id and keeps the original upload", async ({ page }) => {
  test.setTimeout(240_000);
  await enableUploadUrl(page);
  const { posts } = await interceptPosts(page);
  await boot(page);
  await startVsBot(page, {
    seed: "3",
    policy: "eager",
    side: "a",
    deckInfo: "closed",
    deckA: "king-arthur.json",
    deckB: "three-pigs.json",
  });
  await playVsBotUntilOutcome(page);
  await expect(page.locator("#outcomeScreen")).toBeVisible();
  await expect.poll(() => posts.length, { timeout: 15_000 }).toBe(1);
  const first = posts[0]!;
  expect(first.status).toBe("finished");
  expect(first.botPolicy).toBe("eager");
  expect(first.humanSide).toBe("a");
  expect(first.deckInfo).toBe("closed");
  expect(first.undoCount).toBe(0);

  await expect(page.locator("#undoRoundBtn")).toBeVisible();
  await page.locator("#undoRoundBtn").click();
  await passIfNeeded(page);
  await expect(page.locator("#outcomeScreen")).toBeHidden();
  await expect(page.locator("#readyBtn")).toBeVisible({ timeout: 20_000 });
  await playVsBotUntilOutcome(page);
  await expect(page.locator("#outcomeScreen")).toBeVisible();
  await expect.poll(() => posts.length, { timeout: 15_000 }).toBe(2);
  const second = posts[1]!;
  expect(second.id).not.toBe(first.id);
  expect(second.status).toBe("finished");
  expect(second.botPolicy).toBe("eager");
  expect(second.humanSide).toBe("a");
  expect(second.botSide).toBe("b");
  expect(second.deckInfo).toBe("closed");
  expect(second.undoCount).toBe(1);
  expect(posts[0]!.id).toBe(first.id);
  expect(posts[0]!.status).toBe("finished");
  const recent = await page.evaluate(
    () => JSON.parse(localStorage.getItem("kestrel.recentGames") ?? "[]") as { title: string }[],
  );
  expect(recent.filter((g) => g.title.startsWith("vs-bot")).length).toBe(2);
});

test("a 400 or 413 envelope is dropped and backfill continues", async ({ page }) => {
  test.setTimeout(60_000);
  const recordA = {
    version: 1,
    start: "{}",
    mulligans: [0, 0],
    rounds: [[[], []]],
    meta: { seed: 21 },
  };
  const recordB = {
    version: 1,
    start: "{}",
    mulligans: [0, 0],
    rounds: [[[], []], [[], []]],
    meta: { seed: 22 },
  };
  const recordC = {
    version: 1,
    start: "{}",
    mulligans: [0, 0],
    rounds: [[[], []], [[], []], [[], []]],
    meta: { seed: 23 },
  };
  await page.addInitScript(
    ({ a, b, c }) => {
      localStorage.setItem("kestrel.uploadUrl", "/api/games");
      localStorage.setItem(
        "kestrel.recentGames",
        JSON.stringify([
          { id: "reject400", at: 1_700_000_001_000, title: "vs-bot round 1", record: a },
          { id: "reject413", at: 1_700_000_001_100, title: "vs-bot round 2", record: b },
          { id: "keepgoing", at: 1_700_000_001_200, title: "vs-bot seed 23", record: c },
        ]),
      );
    },
    { a: recordA, b: recordB, c: recordC },
  );
  const { posts, statusCodes } = await interceptPosts(page, {
    statusForId: { reject400: 400, reject413: 413, keepgoing: 200 },
  });
  await boot(page);
  await expect.poll(() => posts.length, { timeout: 30_000 }).toBe(3);
  expect(posts.map((p) => p.id)).toEqual(["reject400", "reject413", "keepgoing"]);
  expect(statusCodes).toEqual([400, 413, 200]);
  const queue = await page.evaluate(() => JSON.parse(localStorage.getItem("kestrel.uploadQueue") ?? "[]") as { id: string }[]);
  expect(queue.map((q) => q.id)).not.toContain("reject400");
  expect(queue.map((q) => q.id)).not.toContain("reject413");
  const remaining = await page.evaluate(() => JSON.parse(localStorage.getItem("kestrel.recentGames") ?? "[]"));
  expect(remaining).toHaveLength(3);
  await page.reload();
  await expect(page.locator("#engineVersion")).not.toHaveText("…", { timeout: 30_000 });
  await page.waitForTimeout(2000);
  expect(posts.length).toBe(3);
});
