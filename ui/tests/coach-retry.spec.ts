import { expect, test, type Page, type Route } from "@playwright/test";
import { boot, keepAll, passIfNeeded, readyEmpty } from "./helpers.ts";
import type { CoachFinding, CoachGrade, CoachLimits, CoachReport, CoachSample, CoachVerdict } from "../src/coach.ts";
import type { Plan, Play } from "../src/types.ts";

const FAST: CoachLimits = {
  candidateRuns: 1,
  screenBatch: 4,
  screenMax: 4,
  confirmSamples: 4,
  chunk: 4,
  horizonScreen: 0,
  horizonConfirm: 0,
};

const SAMPLE_GRADE: CoachLimits = {
  candidateRuns: 1,
  screenBatch: 4,
  screenMax: 4,
  confirmSamples: 12,
  chunk: 4,
  horizonScreen: 0,
  horizonConfirm: 0,
};

const REVIEW_WHILE_GRADE: CoachLimits = {
  candidateRuns: 3,
  screenBatch: 16,
  screenMax: 32,
  confirmSamples: 32,
  chunk: 4,
  horizonScreen: 0,
  horizonConfirm: 0,
};

const LEAVE_GRADE: CoachLimits = {
  candidateRuns: 1,
  screenBatch: 4,
  screenMax: 4,
  confirmSamples: 48,
  chunk: 4,
  horizonScreen: 0,
  horizonConfirm: 3,
};

type Envelope = { id: string; status: string; startedFrom: string | null; record: { rounds: unknown[] } };

type Kestrel = {
  catalog: {
    cards: { id: string; name: string; kind: string }[];
    decks: { file: string; name: string; legendary: string; cards: string[] }[];
  };
  game: { snapshot: () => string; record: () => string } | null;
  Game: {
    fromSnapshot: (json: string) => {
      setDeckInfo: (m: "open" | "closed") => void;
      coachSamples: (
        p: number,
        plansJson: string,
        seed: string,
        first: number,
        count: number,
        horizon: number,
        full: boolean,
      ) => string;
      botPlan: (policy: string, p: number, seed: number) => string;
      legalPlays: (p: number, planJson: string) => string;
      view: (v: number) => string;
      mulligan: (p: number, mask: number) => void;
      free: () => void;
    };
    fromRecord: (json: string, n: number) => {
      snapshot: () => string;
      botPlan: (policy: string, p: number, seed: number) => string;
      legalPlays: (p: number, planJson: string) => string;
      view: (v: number) => string;
      free: () => void;
    };
    new (seed: number, da: string, db: string): {
      mulligan: (p: number, mask: number) => void;
      snapshot: () => string;
      view: (v: number) => string;
      botPlan: (policy: string, p: number, seed: number) => string;
      resolve: (a: string, b: string) => string;
      free: () => void;
    };
  };
  view: (v: number) => { round: number; phase: string };
  coach: {
    report: () => CoachReport;
    workerCount: number;
    chunksStarted: number;
    grade: (
      finding: CoachFinding,
      plan: Plan,
      onProgress?: (done: number, total: number) => void,
    ) => Promise<CoachGrade>;
    cancelGrade: () => void;
    setPaused: (on: boolean) => void;
    lastGradeRows: CoachSample[] | null;
    dispose: () => void;
  } | null;
  Coach: new (opts: {
    seat: 0 | 1;
    deckInfo: "open" | "closed";
    workers?: number;
    limits?: CoachLimits;
  }) => {
    addTurn: (t: { round: number; snapshot: string; plan: Plan }) => void;
    finish: () => void;
    report: () => CoachReport;
    dispose: () => void;
    chunksStarted: number;
    grade: (
      finding: CoachFinding,
      plan: Plan,
      onProgress?: (done: number, total: number) => void,
    ) => Promise<CoachGrade>;
    cancelGrade: () => void;
    setPaused: (on: boolean) => void;
    lastGradeRows: CoachSample[] | null;
    onUpdate: ((r: CoachReport) => void) | null;
  };
  showCoachReport: (r: CoachReport) => void;
  gradeVerdict: (input: {
    kind: CoachFinding["kind"];
    wonRate: number;
    diffBetter: number;
    seBetter: number;
    diffPlayed: number;
    sePlayed: number;
  }) => CoachVerdict;
  stageSeed: (round: number, stage: number, extra?: number) => string;
  setPlan: (p: 0 | 1, plan: Plan) => void;
};

function kestrel(page: Page): Promise<Kestrel> {
  return page.evaluate(() => (window as unknown as { __kestrel: Kestrel }).__kestrel);
}

async function installCoachHook(page: Page, limits: CoachLimits = FAST, workers = 2): Promise<void> {
  await page.addInitScript(
    ({ limits: L, workers: W }) => {
      const w = window as unknown as { __kestrelCoachLimits?: CoachLimits; __kestrelCoachWorkers?: number };
      w.__kestrelCoachLimits = L;
      w.__kestrelCoachWorkers = W;
    },
    { limits, workers },
  );
}

async function startVsBot(
  page: Page,
  opts?: { seed?: string; side?: "a" | "b"; policy?: string; deckInfo?: "open" | "closed" },
): Promise<void> {
  await page.locator("#modeSelect").selectOption("vs-bot");
  await page.locator("#humanSideSelect").selectOption(opts?.side ?? "a");
  await page.locator("#vsBotPolicy").selectOption(opts?.policy ?? "eager");
  await page.locator("#deckInfoSelect").selectOption(opts?.deckInfo ?? "closed");
  await page.locator("#deckASelect").selectOption("king-arthur.json");
  await page.locator("#deckBSelect").selectOption("three-pigs.json");
  await page.locator("#seedInput").fill(opts?.seed ?? "3");
  await page.locator("#startBtn").click();
  await keepAll(page);
  await passIfNeeded(page);
  await expect(page.locator("#readyBtn")).toBeVisible({ timeout: 30_000 });
}

async function playVsBotRound(page: Page): Promise<boolean> {
  await readyEmpty(page);
  await expect(page.locator("#botThinking")).toBeHidden({ timeout: 60_000 });
  const outcome = page.locator("#outcomeScreen");
  const skip = page.locator("#revealSkip");
  await expect.poll(async () => (await outcome.isVisible()) || (await skip.isEnabled()), { timeout: 30_000 }).toBe(true);
  if (await outcome.isVisible()) return true;
  await skip.click();
  await passIfNeeded(page);
  return await outcome.isVisible();
}

async function playUntilOutcome(page: Page): Promise<void> {
  for (let i = 0; i < 40; i++) {
    if (await page.locator("#outcomeScreen").isVisible()) return;
    if (await page.locator("#keepAllBtn").isVisible()) {
      await page.locator("#keepAllBtn").click();
      await passIfNeeded(page);
      continue;
    }
    if (await page.locator("#readyBtn").isVisible()) {
      if (await playVsBotRound(page)) return;
      continue;
    }
    if (await page.locator("#revealSkip").isEnabled()) {
      await page.locator("#revealSkip").click();
      await passIfNeeded(page);
      continue;
    }
    await page.waitForTimeout(80);
  }
  await expect(page.locator("#outcomeScreen")).toBeVisible({ timeout: 5_000 });
}

function unitPlay(hand: number, l: number, s: number): Play {
  return { play: "unit", hand, l, s, targets: [], choices: [] };
}

function finding(
  partial: Partial<CoachFinding> & Pick<CoachFinding, "round" | "kind" | "played" | "better">,
): CoachFinding {
  return {
    snapshot: "",
    playedWin: 0.49,
    betterWin: 0.82,
    diff: 0.33,
    se: 0.01,
    samples: 4,
    ...partial,
  };
}

function dummySamples(v: number, end: number, n: number): CoachSample[] {
  return Array.from({ length: n }, () => ({ v, won: false, lost: false, end }));
}

async function enableUploadUrl(page: Page): Promise<void> {
  await page.addInitScript(() => {
    localStorage.setItem("kestrel.uploadUrl", "/api/games");
  });
}

async function interceptPosts(page: Page): Promise<{ posts: Envelope[] }> {
  const posts: Envelope[] = [];
  await page.route("**/api/games", async (route: Route) => {
    const req = route.request();
    if (req.method() !== "POST") {
      await route.fulfill({ status: 404, body: "no" });
      return;
    }
    const body = JSON.parse(req.postData() ?? "null") as Envelope;
    posts.push(body);
    await route.fulfill({
      status: 200,
      contentType: "application/json",
      headers: { "Cache-Control": "no-store" },
      body: JSON.stringify({ ok: true, id: body.id }),
    });
  });
  return { posts };
}

async function overlaySamplingFinding(page: Page, samples: number): Promise<number> {
  return page.evaluate((n) => {
    const k = (window as unknown as { __kestrel: Kestrel }).__kestrel;
    const recJson = k.game!.record();
    const rec = JSON.parse(recJson) as { rounds: Plan[][] };
    const nRounds = rec.rounds.length;
    if (nRounds < 1) throw new Error("no rounds");
    const round = nRounds;
    const g = k.Game.fromRecord(recJson, nRounds - 1);
    const snapshot = g.snapshot();
    let played = JSON.parse(g.botPlan("eager", 0, 1000)) as Plan;
    let better = JSON.parse(g.botPlan("random", 0, 2000)) as Plan;
    const legal = JSON.parse(g.legalPlays(0, "[]")) as Play[];
    const key = (p: Plan) => JSON.stringify(p);
    if (!played.length && legal[0]) played = [legal[0]!];
    if (!better.length || key(better) === key(played)) {
      for (const play of legal) {
        const cand = [play];
        if (key(cand) !== key(played)) {
          better = cand;
          break;
        }
      }
    }
    g.free();
    const playedSamples = Array.from({ length: n }, () => ({ v: 0.4, won: false, lost: false, end: 0.4 }));
    const betterSamples = Array.from({ length: n }, () => ({ v: 0.8, won: false, lost: false, end: 0.8 }));
    k.showCoachReport({
      findings: [
        {
          round,
          kind: "misplay",
          played,
          better,
          snapshot,
          playedWin: 0.4,
          betterWin: 0.8,
          diff: 0.4,
          se: 0.01,
          samples: n,
          playedSamples,
          betterSamples,
        },
      ],
      turns: [{ round, win: 0.4 }],
      checked: 1,
      total: 1,
      done: true,
    });
    return round;
  }, samples);
}

async function overlayFinding(
  page: Page,
  round: number,
  extra?: Partial<CoachFinding> & { findings?: CoachFinding[] },
): Promise<void> {
  const findings = extra?.findings ?? [
    finding({
      round,
      kind: "misplay",
      played: [],
      better: [unitPlay(1, 0, 0)],
      playedWin: 0.49,
      betterWin: 0.82,
      diff: 0.33,
      se: 0.01,
      samples: 4,
      playedSamples: dummySamples(0.49, 0.49, 4),
      betterSamples: dummySamples(0.82, 0.82, 4),
      ...extra,
    }),
  ];
  await page.evaluate(
    (r) => {
      (window as unknown as { __kestrel: Kestrel }).__kestrel.showCoachReport(r);
    },
    {
      findings,
      turns: findings.map((f) => ({ round: f.round, win: f.playedWin })),
      checked: findings.length,
      total: findings.length,
      done: true,
    } satisfies CoachReport,
  );
}

async function historyRoundLabels(page: Page): Promise<string[]> {
  const fromOutcome = page.locator("#outcomeHistoryBtn");
  if (await page.locator("#outcomeScreen").isVisible()) {
    await fromOutcome.click();
  } else {
    await page.locator("#historyBtn").click();
  }
  await expect(page.locator("#historyRoundSelect")).toBeVisible();
  const labels = await page.locator("#historyRoundSelect option").allTextContents();
  if (await page.locator("#historyBackBtn").isVisible()) {
    await page.locator("#historyBackBtn").click();
  }
  return labels;
}

async function recentCount(page: Page): Promise<number> {
  return page.evaluate(() => {
    try {
      const raw = localStorage.getItem("kestrel.recentGames");
      const list = raw ? (JSON.parse(raw) as unknown[]) : [];
      return Array.isArray(list) ? list.length : 0;
    } catch {
      return 0;
    }
  });
}

test.describe("coach retry", () => {
  test.describe.configure({ timeout: 180_000 });

  test("Try again, commit a move, go back: same findings, same history, Show turn, no second original upload", async ({
    page,
  }) => {
    await enableUploadUrl(page);
    const { posts } = await interceptPosts(page);
    await installCoachHook(page);
    await boot(page);
    await startVsBot(page, { seed: "3" });
    await playUntilOutcome(page);
    await expect(page.locator("#outcomeScreen")).toBeVisible();
    await expect.poll(() => posts.filter((p) => p.status === "finished").length, { timeout: 30_000 }).toBeGreaterThan(0);
    const originalId = posts.find((p) => p.status === "finished")!.id;
    const uploadsOfOriginal = () => posts.filter((p) => p.id === originalId).length;
    const originalUploads = uploadsOfOriginal();
    const recentsBefore = await recentCount(page);

    const recRounds = await page.evaluate(() => {
      const k = (window as unknown as { __kestrel: Kestrel }).__kestrel;
      return (JSON.parse(k.game!.record()) as { rounds: unknown[] }).rounds.length;
    });
    expect(recRounds).toBeGreaterThanOrEqual(1);
    const targetRound = recRounds >= 2 ? 2 : 1;
    const historyBefore = await historyRoundLabels(page);
    await overlayFinding(page, targetRound);
    const findingText = await page.locator("#coachPanel").innerText();
    await expect(page.locator(".coach-play-again")).toHaveText("Try again");

    await page.locator(".coach-play-again").click();
    await expect(page.locator("#outcomeScreen")).toBeHidden();
    await expect(page.locator("#backToReviewBtn")).toBeVisible();
    await expect(page.locator("#backToReviewBtn")).toHaveText("◀ Back to my costly turns");
    if (await page.locator("#keepAllBtn").isVisible()) {
      await keepAll(page);
      await passIfNeeded(page);
    }
    await expect(page.locator("#readyBtn")).toBeVisible({ timeout: 15_000 });
    await readyEmpty(page);
    await expect(page.locator("#botThinking")).toBeHidden({ timeout: 60_000 });
    await expect(page.locator("#revealNext")).toBeVisible();

    await page.locator("#backToReviewBtn").click();
    await expect(page.locator("#outcomeScreen")).toBeVisible();
    await expect(page.locator("#coachPanel")).toBeVisible();
    await expect(page.locator("#coachPanel")).toContainText("Your costly turns");
    expect(await page.locator("#coachPanel").innerText()).toContain(findingText.split("\n")[0]!);
    await expect(page.locator(".coach-finding")).toHaveCount(1);
    await expect(page.locator(".coach-play-again")).toHaveCount(1);

    const historyAfter = await historyRoundLabels(page);
    expect(historyAfter).toEqual(historyBefore);

    await expect(page.locator("#outcomeScreen")).toBeVisible();
    await page.locator(".coach-show-turn").click();
    await expect(page.locator("#historyBackBtn")).toBeVisible();
    await expect(page.locator("#historyRoundSelect option:checked")).toHaveText(new RegExp(`Round ${targetRound}`));
    await page.locator("#historyBackBtn").click();
    await expect(page.locator("#outcomeScreen")).toBeVisible();
    await expect(page.locator("#coachPanel .coach-finding")).toHaveCount(1);

    expect(uploadsOfOriginal()).toBe(originalUploads);
    expect(await recentCount(page)).toBe(recentsBefore);
  });

  test("back from planning, from reveal, from history and from the retry's Game over screen", async ({ page }) => {
    test.setTimeout(240_000);
    await installCoachHook(page);
    await boot(page);
    await startVsBot(page, { seed: "3" });
    await playUntilOutcome(page);
    const recRounds = await page.evaluate(() => {
      const k = (window as unknown as { __kestrel: Kestrel }).__kestrel;
      return (JSON.parse(k.game!.record()) as { rounds: unknown[] }).rounds.length;
    });
    const lastRound = recRounds;
    const earlyRound = recRounds >= 2 ? 1 : recRounds;

    const backToList = async () => {
      await expect(page.locator("#backToReviewBtn")).toBeVisible();
      await page.locator("#backToReviewBtn").click();
      await expect(page.locator("#outcomeScreen")).toBeVisible();
      await expect(page.locator("#coachPanel")).toBeVisible();
      await expect(page.locator(".coach-finding")).toHaveCount(1);
      await expect(page.locator("#backToReviewBtn")).toBeHidden();
    };

    await overlayFinding(page, earlyRound);

    await page.locator(".coach-play-again").click();
    if (await page.locator("#keepAllBtn").isVisible()) {
      await keepAll(page);
      await passIfNeeded(page);
    }
    await expect(page.locator("#readyBtn")).toBeVisible({ timeout: 15_000 });
    await expect(page.locator("#backToReviewBtn")).toBeVisible();
    await backToList();

    await page.locator(".coach-play-again").click();
    if (await page.locator("#keepAllBtn").isVisible()) {
      await keepAll(page);
      await passIfNeeded(page);
    }
    await expect(page.locator("#readyBtn")).toBeVisible({ timeout: 15_000 });
    await readyEmpty(page);
    await expect(page.locator("#botThinking")).toBeHidden({ timeout: 60_000 });
    await expect(page.locator("#revealNext")).toBeVisible();
    await expect(page.locator("#backToReviewBtn")).toBeVisible();
    await backToList();

    await page.locator(".coach-play-again").click();
    if (await page.locator("#keepAllBtn").isVisible()) {
      await keepAll(page);
      await passIfNeeded(page);
    }
    await expect(page.locator("#readyBtn")).toBeVisible({ timeout: 15_000 });
    await readyEmpty(page);
    await expect(page.locator("#botThinking")).toBeHidden({ timeout: 60_000 });
    await expect(page.locator("#historyBtn")).toBeEnabled();
    await page.locator("#historyBtn").click();
    await expect(page.locator("#historyBackBtn")).toBeVisible();
    await expect(page.locator("#backToReviewBtn")).toBeVisible();
    await backToList();

    await overlayFinding(page, lastRound);
    await page.locator(".coach-play-again").click();
    if (await page.locator("#keepAllBtn").isVisible()) {
      await keepAll(page);
      await passIfNeeded(page);
    }
    await playUntilOutcome(page);
    await expect(page.locator("#outcomeScreen")).toBeVisible();
    await expect(page.locator("#coachPanel")).toBeHidden();
    await expect(page.locator("#backToReviewBtn")).toBeVisible();
    await expect(page.locator("#coachGrade")).toBeVisible();
    await backToList();
  });

  test("two retries of different findings in a row", async ({ page }) => {
    await installCoachHook(page);
    await boot(page);
    await startVsBot(page, { seed: "3" });
    if (!(await page.locator("#outcomeScreen").isVisible())) await playVsBotRound(page);
    await playUntilOutcome(page);
    const recRounds = await page.evaluate(() => {
      const k = (window as unknown as { __kestrel: Kestrel }).__kestrel;
      return (JSON.parse(k.game!.record()) as { rounds: unknown[] }).rounds.length;
    });
    expect(recRounds).toBeGreaterThanOrEqual(2);
    const a = 1;
    const b = recRounds >= 3 ? 2 : recRounds;
    await overlayFinding(page, a, {
      findings: [
        finding({ round: a, kind: "misplay", played: [], better: [unitPlay(1, 0, 0)] }),
        finding({ round: b, kind: "misplay", played: [], better: [unitPlay(2, 0, 1)] }),
      ],
    });
    await expect(page.locator(".coach-finding")).toHaveCount(2);

    await page.locator(`.coach-play-again[data-round="${a}"]`).click();
    if (await page.locator("#keepAllBtn").isVisible()) {
      await keepAll(page);
      await passIfNeeded(page);
    }
    await expect(page.locator("#roundNumber")).toHaveText(String(a), { timeout: 15_000 });
    await page.locator("#backToReviewBtn").click();
    await expect(page.locator("#coachPanel .coach-finding")).toHaveCount(2);

    await page.locator(`.coach-play-again[data-round="${b}"]`).click();
    if (await page.locator("#keepAllBtn").isVisible()) {
      await keepAll(page);
      await passIfNeeded(page);
    }
    await expect(page.locator("#roundNumber")).toHaveText(String(b), { timeout: 15_000 });
    await page.locator("#backToReviewBtn").click();
    await expect(page.locator("#outcomeScreen")).toBeVisible();
    await expect(page.locator("#coachPanel .coach-finding")).toHaveCount(2);
    await expect(page.locator(`article.coach-finding[data-round="${a}"]`)).toBeVisible();
    await expect(page.locator(`article.coach-finding[data-round="${b}"]`)).toBeVisible();
  });

  test("retry while the coach is still checking: the list completes", async ({ page }) => {
    test.setTimeout(240_000);
    await installCoachHook(
      page,
      {
        candidateRuns: 3,
        screenBatch: 16,
        screenMax: 32,
        confirmSamples: 32,
        chunk: 4,
        horizonScreen: 0,
        horizonConfirm: 0,
      },
      1,
    );
    await boot(page);
    await startVsBot(page, { seed: "3" });
    await playUntilOutcome(page);
    const panel = page.locator("#coachPanel");
    await expect(panel).toBeVisible();
    await expect(panel).toContainText(/Checking your turns|Checked/);
    await expect(page.locator(".coach-finding").first()).toBeVisible({ timeout: 120_000 });
    const stateBefore = await panel.getAttribute("data-coach-state");
    if (stateBefore === "done") {
      test.info().annotations.push({ type: "note", description: "coach finished before retry; still checks completion after" });
    }
    await page.locator(".coach-play-again").first().click();
    await expect(page.locator("#backToReviewBtn")).toBeVisible();
    await page.locator("#backToReviewBtn").click();
    await expect(panel).toBeVisible();
    await expect(panel).toHaveAttribute("data-coach-state", "done", { timeout: 180_000 });
    await expect(panel).toContainText("done");
    await expect(panel.locator(".coach-finding").first()).toBeVisible();
  });

  test("grade for better plan is right with no sample job; original is costly; third matches coachSamples", async ({
    page,
  }) => {
    await installCoachHook(page);
    await boot(page);
    await expect(page.locator("#startScreen")).toBeVisible();

    const out = await page.evaluate(async (fast) => {
      const k = (window as unknown as { __kestrel: Kestrel }).__kestrel;
      const a = k.catalog.decks.find((d) => d.file === "three-pigs.json")!;
      const b = k.catalog.decks.find((d) => d.file === "king-arthur.json")!;
      const da = JSON.stringify({ name: a.name, legendary: a.legendary, cards: a.cards });
      const db = JSON.stringify({ name: b.name, legendary: b.legendary, cards: b.cards });
      const g = new k.Game(7, da, db);
      g.mulligan(0, 0);
      g.mulligan(1, 0);
      const v = JSON.parse(g.view(-1)) as { round: number };
      const snapshot = g.snapshot();
      const played = JSON.parse(g.botPlan("eager", 0, 1000)) as Plan;
      const better = JSON.parse(g.botPlan("random", 0, 2000)) as Plan;
      const legal = JSON.parse(g.legalPlays(0, "[]")) as Play[];
      const key = (p: Plan) => JSON.stringify(p);
      let third: Plan = [];
      for (const play of legal) {
        const cand = [play];
        if (key(cand) !== key(played) && key(cand) !== key(better)) {
          third = cand;
          break;
        }
      }
      if (!third.length && legal[0]) third = [legal[0]!, legal[0]!].slice(0, 1);
      const seed = k.stageSeed(v.round, 3);
      const n = fast.confirmSamples ?? 4;
      const horizon = fast.horizonConfirm ?? 0;
      const parseRows = (json: string): CoachSample[] => {
        const blocks = JSON.parse(json) as CoachSample[][];
        return blocks.map((row) => {
          const s = row[0]!;
          return { v: Number(s.v), won: !!s.won, lost: !!s.lost, end: s.end == null ? null : Number(s.end) };
        });
      };
      const gg = k.Game.fromSnapshot(snapshot);
      gg.setDeckInfo("closed");
      const playedSamples = parseRows(gg.coachSamples(0, JSON.stringify([played]), seed, 0, n, horizon, true));
      const betterSamples = parseRows(gg.coachSamples(0, JSON.stringify([better]), seed, 0, n, horizon, true));
      const thirdDirect = parseRows(gg.coachSamples(0, JSON.stringify([third]), seed, 0, n, horizon, true));
      gg.free();
      g.free();
      const mean = (xs: number[]) => xs.reduce((p, c) => p + c, 0) / xs.length;
      const playedWin = mean(playedSamples.map((s) => s.end ?? 0.5));
      const betterWin = mean(betterSamples.map((s) => s.end ?? 0.5));
      const finding: CoachFinding = {
        round: v.round,
        kind: "misplay",
        played,
        better,
        snapshot,
        playedWin,
        betterWin,
        diff: 0.33,
        se: 0.01,
        samples: n,
        playedSamples,
        betterSamples,
      };
      const c = new k.Coach({ seat: 0, deckInfo: "closed", workers: 2, limits: fast });
      const beforeBetter = c.chunksStarted;
      const betterGrade = await c.grade(finding, better);
      const afterBetter = c.chunksStarted;
      const beforePlayed = c.chunksStarted;
      const playedGrade = await c.grade(finding, played);
      const afterPlayed = c.chunksStarted;
      const thirdGrade = await c.grade(finding, third);
      const thirdRows = c.lastGradeRows;
      c.dispose();
      return {
        betterGrade,
        playedGrade,
        thirdGrade,
        thirdRows,
        thirdDirect,
        beforeBetter,
        afterBetter,
        beforePlayed,
        afterPlayed,
        playedWin: finding.playedWin,
        thirdEmpty: third.length === 0 && key(third) === key(played),
      };
    }, FAST);

    expect(out.betterGrade.verdict).toBe("right");
    expect(out.afterBetter).toBe(out.beforeBetter);
    expect(out.playedGrade.verdict).toBe("costly");
    expect(out.playedGrade.win).toBeCloseTo(out.playedWin, 10);
    expect(out.afterPlayed).toBe(out.beforePlayed);
    expect(out.thirdEmpty).toBe(false);
    expect(out.thirdRows).toEqual(out.thirdDirect);
  });

  test("verdict thresholds as a pure function, one case per verdict", async ({ page }) => {
    await installCoachHook(page);
    await boot(page);
    const cases = await page.evaluate(() => {
      const k = (window as unknown as { __kestrel: Kestrel }).__kestrel;
      const run = (
        name: string,
        input: {
          kind: "missed-win" | "misplay";
          wonRate: number;
          diffBetter: number;
          seBetter: number;
          diffPlayed: number;
          sePlayed: number;
        },
      ) => ({ name, got: k.gradeVerdict(input), input });
      return [
        run("right-missed-win", {
          kind: "missed-win",
          wonRate: 0.98,
          diffBetter: -1,
          seBetter: 0.01,
          diffPlayed: 0,
          sePlayed: 0.01,
        }),
        run("missed-again", {
          kind: "missed-win",
          wonRate: 0.979,
          diffBetter: 1,
          seBetter: 0.001,
          diffPlayed: 1,
          sePlayed: 0.001,
        }),
        run("best", {
          kind: "misplay",
          wonRate: 0.5,
          diffBetter: 0.05,
          seBetter: 0.02,
          diffPlayed: 0.2,
          sePlayed: 0.01,
        }),
        run("right", {
          kind: "misplay",
          wonRate: 0.5,
          diffBetter: -0.049,
          seBetter: 0.2,
          diffPlayed: 0,
          sePlayed: 0.2,
        }),
        run("improved", {
          kind: "misplay",
          wonRate: 0.5,
          diffBetter: -0.1,
          seBetter: 0.01,
          diffPlayed: 0.05,
          sePlayed: 0.025,
        }),
        run("costly", {
          kind: "misplay",
          wonRate: 0.5,
          diffBetter: -0.1,
          seBetter: 0.01,
          diffPlayed: 0.01,
          sePlayed: 0.01,
        }),
      ];
    });
    const expected: Record<string, CoachVerdict> = {
      "right-missed-win": "right",
      "missed-again": "missed-again",
      best: "best",
      right: "right",
      improved: "improved",
      costly: "costly",
    };
    for (const c of cases) {
      expect(c.got, c.name).toBe(expected[c.name]);
    }
    expect(cases).toHaveLength(6);
  });

  test("undo removes the grade, a new commit gets a new one, a late result of the old attempt is ignored", async ({
    page,
  }) => {
    await installCoachHook(page);
    await boot(page);
    await startVsBot(page, { seed: "3" });
    await playVsBotRound(page);
    if (await page.locator("#outcomeScreen").isVisible()) {
      /* game already over after one round */
    } else {
      await expect(page.locator("#readyBtn")).toBeVisible();
    }
    const round = await page.evaluate(() => {
      const k = (window as unknown as { __kestrel: Kestrel }).__kestrel;
      return (JSON.parse(k.game!.record()) as { rounds: unknown[] }).rounds.length || 1;
    });
    await overlayFinding(page, round);
    await page.locator(".coach-play-again").click();
    if (await page.locator("#keepAllBtn").isVisible()) {
      await keepAll(page);
      await passIfNeeded(page);
    }
    await expect(page.locator("#readyBtn")).toBeVisible({ timeout: 15_000 });
    await readyEmpty(page);
    await expect(page.locator("#botThinking")).toBeHidden({ timeout: 60_000 });
    await expect(page.locator("#coachGrade")).toBeVisible();
    await expect(page.locator("#coachGrade")).toContainText(/Checking your move|Win chance|Couldn't check/);
    await expect(page.locator("#coachGrade")).not.toHaveAttribute("data-attempt", "", { timeout: 30_000 });
    const attempt1 = await page.locator("#coachGrade").getAttribute("data-attempt");
    await expect(page.locator("#coachGrade")).toHaveAttribute("data-verdict", /right|best|improved|costly|missed-again|error/, {
      timeout: 30_000,
    });

    await page.locator("#undoRoundBtn").click();
    await expect(page.locator("#readyBtn")).toBeVisible();
    await expect(page.locator("#coachGrade")).toBeHidden();

    await readyEmpty(page);
    await expect(page.locator("#botThinking")).toBeHidden({ timeout: 60_000 });
    await expect(page.locator("#coachGrade")).toBeVisible();
    await expect.poll(async () => page.locator("#coachGrade").getAttribute("data-attempt")).not.toBe(attempt1);
    const attempt2 = await page.locator("#coachGrade").getAttribute("data-attempt");
    expect(attempt2).not.toBe(attempt1);

    await page.evaluate((stale) => {
      const el = document.getElementById("coachGrade");
      if (!el) return;
      el.dispatchEvent(new CustomEvent("kestrel-coach-grade-stale", { detail: { attempt: Number(stale) } }));
    }, attempt1);
    await expect(page.locator("#coachGrade")).toHaveAttribute("data-attempt", attempt2!);
    await expect(page.locator("#coachGrade")).toBeVisible();
  });

  test("the better play is not in the DOM text before Show the better play is pressed", async ({ page }) => {
    await installCoachHook(page);
    await boot(page);
    await startVsBot(page, { seed: "3" });
    await playVsBotRound(page);
    const built = await page.evaluate(() => {
      const k = (window as unknown as { __kestrel: Kestrel }).__kestrel;
      const gargoyle = k.catalog.cards.find((c) => c.id === "gargoyle");
      if (!gargoyle) throw new Error("missing gargoyle");
      const rec = JSON.parse(k.game!.record()) as { rounds: unknown[] };
      const snap = {
        version: 1,
        cards: [gargoyle.id],
        locations: ["<none>", "<none>", "<none>"],
        state: {
          board: [
            [
              [null, null, null],
              [null, null, null],
              [null, { uid: 50, card: 0, owner: 0, power: 1, health: 4, damage: 0, traits: {}, moved_this_round: false }, null],
            ],
            [
              [null, null, null],
              [null, null, null],
              [null, null, null],
            ],
          ],
          players: [
            {
              hand: [{ uid: 10, card: 0, cost_delta: 0, temporary: false, discard_before_combat: null, muted: false }],
            },
            { hand: [] },
          ],
        },
      };
      return { snapshot: JSON.stringify(snap), name: gargoyle.name, round: rec.rounds.length || 1 };
    });
    await page.evaluate(
      ({ snapshot, round, name: _name }) => {
        const k = (window as unknown as { __kestrel: Kestrel }).__kestrel;
        const samples = Array.from({ length: 4 }, () => ({ v: 0.4, won: false, lost: false, end: 0.4 }));
        const betterSamples = Array.from({ length: 4 }, () => ({ v: 0.8, won: false, lost: false, end: 0.8 }));
        k.showCoachReport({
          findings: [
            {
              round,
              kind: "misplay",
              played: [],
              better: [{ play: "unit", hand: 10, l: 0, s: 0, targets: [], choices: [] }],
              snapshot,
              playedWin: 0.4,
              betterWin: 0.8,
              diff: 0.4,
              se: 0.01,
              samples: 4,
              playedSamples: samples,
              betterSamples,
            },
          ],
          turns: [{ round, win: 0.4 }],
          checked: 1,
          total: 1,
          done: true,
        });
      },
      built,
    );
    await expect(page.locator("#coachPanel")).toContainText(built.name);
    await page.locator(".coach-play-again").click();
    if (await page.locator("#keepAllBtn").isVisible()) {
      await keepAll(page);
      await passIfNeeded(page);
    }
    await expect(page.locator("#readyBtn")).toBeVisible({ timeout: 15_000 });
    await readyEmpty(page);
    await expect(page.locator("#botThinking")).toBeHidden({ timeout: 60_000 });
    await expect(page.locator("#coachGrade")).toBeVisible();
    await expect(page.locator("#coachGrade")).toHaveAttribute("data-verdict", /costly|improved|missed-again|right|best|error/, {
      timeout: 30_000,
    });
    const grade = page.locator("#coachGrade");
    const verdict = await grade.getAttribute("data-verdict");
    if (verdict === "costly" || verdict === "improved" || verdict === "missed-again") {
      await expect(grade.getByRole("button", { name: "Show the better play" })).toBeVisible();
      const text = await grade.innerText();
      expect(text).not.toContain(built.name);
      await grade.getByRole("button", { name: "Show the better play" }).click();
      await expect(grade).toContainText(built.name);
    } else {
      expect(verdict, "empty replay of the original plan should stay costly").toBe("costly");
    }
  });

  test("#readyBtn and #revealNext have the same bounding boxes with and without the grade card at 1366x768", async ({
    page,
  }) => {
    await page.setViewportSize({ width: 1366, height: 768 });
    await installCoachHook(page);
    await boot(page);
    await startVsBot(page, { seed: "3" });
    await expect(page.locator("#readyBtn")).toBeVisible();

    const box = async (sel: string) => {
      const b = await page.locator(sel).boundingBox();
      expect(b, sel).toBeTruthy();
      return { x: b!.x, y: b!.y, width: b!.width, height: b!.height };
    };
    const same = (
      a: { x: number; y: number; width: number; height: number },
      b: { x: number; y: number; width: number; height: number },
      label: string,
    ) => {
      expect(Math.abs(a.x - b.x), `${label} x`).toBeLessThanOrEqual(1);
      expect(Math.abs(a.y - b.y), `${label} y`).toBeLessThanOrEqual(1);
      expect(Math.abs(a.width - b.width), `${label} w`).toBeLessThanOrEqual(1);
      expect(Math.abs(a.height - b.height), `${label} h`).toBeLessThanOrEqual(1);
    };

    const readyOff = await box("#readyBtn");
    await page.evaluate(() => {
      const el = document.getElementById("coachGrade");
      if (!el) throw new Error("#coachGrade missing");
      el.hidden = false;
      el.innerHTML = `<div class="coach-grade-body">${"<p>Checking your move…</p><p>Win chance 78%. First time 49%, coach's play 82%.</p>".repeat(6)}</div>`;
    });
    await expect(page.locator("#coachGrade")).toBeVisible();
    const readyOn = await box("#readyBtn");
    same(readyOff, readyOn, "#readyBtn");

    await page.evaluate(() => {
      const el = document.getElementById("coachGrade");
      if (el) {
        el.hidden = true;
        el.innerHTML = "";
      }
    });
    await readyEmpty(page);
    await expect(page.locator("#botThinking")).toBeHidden({ timeout: 60_000 });
    await expect(page.locator("#revealNext")).toBeVisible();
    const nextOff = await box("#revealNext");
    await page.evaluate(() => {
      const el = document.getElementById("coachGrade");
      if (!el) throw new Error("#coachGrade missing");
      el.hidden = false;
      el.innerHTML = `<div class="coach-grade-body">${"<p>Checking your move…</p><p>Win chance 78%. First time 49%, coach's play 82%.</p>".repeat(6)}</div>`;
    });
    await expect(page.locator("#coachGrade")).toBeVisible();
    const nextOn = await box("#revealNext");
    same(nextOff, nextOn, "#revealNext");
  });

  test("overlapping grades abort the previous run", async ({ page }) => {
    await installCoachHook(page, SAMPLE_GRADE, 1);
    await boot(page);
    await expect(page.locator("#startScreen")).toBeVisible();

    const out = await page.evaluate(async (limits) => {
      const k = (window as unknown as { __kestrel: Kestrel }).__kestrel;
      const aDeck = k.catalog.decks.find((d) => d.file === "three-pigs.json")!;
      const bDeck = k.catalog.decks.find((d) => d.file === "king-arthur.json")!;
      const da = JSON.stringify({ name: aDeck.name, legendary: aDeck.legendary, cards: aDeck.cards });
      const db = JSON.stringify({ name: bDeck.name, legendary: bDeck.legendary, cards: bDeck.cards });
      const g = new k.Game(7, da, db);
      g.mulligan(0, 0);
      g.mulligan(1, 0);
      const v = JSON.parse(g.view(-1)) as { round: number };
      const snapshot = g.snapshot();
      const played = JSON.parse(g.botPlan("eager", 0, 1000)) as Plan;
      const better = JSON.parse(g.botPlan("random", 0, 2000)) as Plan;
      const legal = JSON.parse(g.legalPlays(0, "[]")) as Play[];
      const key = (p: Plan) => JSON.stringify(p);
      let third: Plan = [];
      for (const play of legal) {
        const cand = [play];
        if (key(cand) !== key(played) && key(cand) !== key(better)) {
          third = cand;
          break;
        }
      }
      if (!third.length && legal[0]) third = [legal[0]!];
      const n = limits.confirmSamples ?? 12;
      const horizon = limits.horizonConfirm ?? 0;
      const seed = k.stageSeed(v.round, 3);
      const parseRows = (json: string): CoachSample[] => {
        const blocks = JSON.parse(json) as CoachSample[][];
        return blocks.map((row) => {
          const s = row[0]!;
          return { v: Number(s.v), won: !!s.won, lost: !!s.lost, end: s.end == null ? null : Number(s.end) };
        });
      };
      const gg = k.Game.fromSnapshot(snapshot);
      gg.setDeckInfo("closed");
      const playedSamples = parseRows(gg.coachSamples(0, JSON.stringify([played]), seed, 0, n, horizon, true));
      const betterSamples = parseRows(gg.coachSamples(0, JSON.stringify([better]), seed, 0, n, horizon, true));
      gg.free();
      g.free();
      const finding: CoachFinding = {
        round: v.round,
        kind: "misplay",
        played,
        better,
        snapshot,
        playedWin: 0.49,
        betterWin: 0.82,
        diff: 0.33,
        se: 0.01,
        samples: n,
        playedSamples,
        betterSamples,
      };
      type Cap = { ok: boolean; name: string; rows: CoachSample[] | null };
      const delay = (ms: number) => new Promise((r) => setTimeout(r, ms));
      const capture = (c: InstanceType<Kestrel["Coach"]>, plan: Plan): Promise<Cap> => {
        const gradeP = c.grade(finding, plan).then(
          () => ({ ok: true, name: "", rows: (c.lastGradeRows ?? []).map((s) => ({ ...s })) }),
          (e: unknown) => {
            const err = e as { name?: string };
            return { ok: false, name: err?.name ?? "", rows: null };
          },
        );
        const timeoutP = delay(20_000).then(() => ({ ok: false, name: "Timeout", rows: null as CoachSample[] | null }));
        return Promise.race([gradeP, timeoutP]);
      };
      const waitStarted = async (c: InstanceType<Kestrel["Coach"]>, prev: number) => {
        for (let i = 0; i < 400; i++) {
          if (c.chunksStarted > prev) return;
          await delay(10);
        }
      };

      const c = new k.Coach({ seat: 0, deckInfo: "closed", workers: 1, limits });
      const hasCancel = typeof c.cancelGrade === "function";
      const startedAB = c.chunksStarted;
      const aP = capture(c, third);
      await waitStarted(c, startedAB);
      const bP = capture(c, third);
      const a = await aP;
      const b = await bP;
      const soloB = await capture(c, third);

      const started3 = c.chunksStarted;
      const t1P = capture(c, third);
      await waitStarted(c, started3);
      const t2P = capture(c, third);
      await delay(20);
      const t3P = capture(c, third);
      const t1 = await t1P;
      const t2 = await t2P;
      const t3 = await t3P;
      const solo3 = await capture(c, third);

      const startedX = c.chunksStarted;
      const xP = capture(c, third);
      await waitStarted(c, startedX);
      if (hasCancel) c.cancelGrade();
      const yP = capture(c, third);
      const x = await xP;
      const y = await yP;
      const soloY = await capture(c, third);
      c.dispose();
      return { hasCancel, a, b, soloB, t1, t2, t3, solo3, x, y, soloY };
    }, SAMPLE_GRADE);

    expect(out.hasCancel, "cancelGrade() must be public").toBe(true);
    expect(out.a.ok).toBe(false);
    expect(out.a.name).toBe("AbortError");
    expect(out.b.ok).toBe(true);
    expect(out.b.rows).toEqual(out.soloB.rows);
    expect(out.t1.ok).toBe(false);
    expect(out.t1.name).toBe("AbortError");
    expect(out.t2.ok).toBe(false);
    expect(out.t2.name).toBe("AbortError");
    expect(out.t3.ok).toBe(true);
    expect(out.t3.rows).toEqual(out.solo3.rows);
    expect(out.x.ok).toBe(false);
    expect(out.x.name).toBe("AbortError");
    expect(out.y.ok).toBe(true);
    expect(out.y.rows).toEqual(out.soloY.rows);
  });

  test("grade does not write paused: unpause during grade lets review finish", async ({ page }) => {
    await installCoachHook(page, REVIEW_WHILE_GRADE, 1);
    await boot(page);
    const out = await page.evaluate(async (limits) => {
      const k = (window as unknown as { __kestrel: Kestrel }).__kestrel;
      const aDeck = k.catalog.decks.find((d) => d.file === "three-pigs.json")!;
      const bDeck = k.catalog.decks.find((d) => d.file === "king-arthur.json")!;
      const da = JSON.stringify({ name: aDeck.name, legendary: aDeck.legendary, cards: aDeck.cards });
      const db = JSON.stringify({ name: bDeck.name, legendary: bDeck.legendary, cards: bDeck.cards });
      const g = new k.Game(7, da, db);
      g.mulligan(0, 0);
      g.mulligan(1, 0);
      const v = JSON.parse(g.view(-1)) as { round: number };
      const snapshot = g.snapshot();
      const played = JSON.parse(g.botPlan("eager", 0, 1000)) as Plan;
      const better = JSON.parse(g.botPlan("random", 0, 2000)) as Plan;
      const legal = JSON.parse(g.legalPlays(0, "[]")) as Play[];
      const key = (p: Plan) => JSON.stringify(p);
      let third: Plan = [];
      for (const play of legal) {
        const cand = [play];
        if (key(cand) !== key(played) && key(cand) !== key(better)) {
          third = cand;
          break;
        }
      }
      if (!third.length && legal[0]) third = [legal[0]!];
      g.free();
      const n = 8;
      const finding: CoachFinding = {
        round: v.round,
        kind: "misplay",
        played,
        better,
        snapshot,
        playedWin: 0.49,
        betterWin: 0.82,
        diff: 0.33,
        se: 0.01,
        samples: n,
        playedSamples: Array.from({ length: n }, () => ({ v: 0.49, won: false, lost: false, end: 0.49 })),
        betterSamples: Array.from({ length: n }, () => ({ v: 0.82, won: false, lost: false, end: 0.82 })),
      };
      const delay = (ms: number) => new Promise((r) => setTimeout(r, ms));
      const c = new k.Coach({ seat: 0, deckInfo: "closed", workers: 1, limits });
      c.addTurn({ round: v.round, snapshot, plan: played });
      c.finish();
      for (let i = 0; i < 400 && c.chunksStarted === 0; i++) await delay(10);
      c.setPaused(true);
      const gp = c.grade(finding, third);
      await delay(40);
      c.setPaused(false);
      await gp;
      const afterGrade = c.report();
      const done = await new Promise<boolean>((resolve) => {
        const t = setTimeout(() => resolve(c.report().done), 60_000);
        c.onUpdate = (r) => {
          if (r.done) {
            clearTimeout(t);
            resolve(true);
          }
        };
        if (c.report().done) {
          clearTimeout(t);
          resolve(true);
        }
      });
      c.dispose();
      return { afterGradeDone: afterGrade.done, done };
    }, REVIEW_WHILE_GRADE);
    expect(out.done).toBe(true);
  });

  test("grade does not write paused: pause during grade holds review until unpause", async ({ page }) => {
    await installCoachHook(page, REVIEW_WHILE_GRADE, 1);
    await boot(page);
    const out = await page.evaluate(async (limits) => {
      const k = (window as unknown as { __kestrel: Kestrel }).__kestrel;
      const aDeck = k.catalog.decks.find((d) => d.file === "three-pigs.json")!;
      const bDeck = k.catalog.decks.find((d) => d.file === "king-arthur.json")!;
      const da = JSON.stringify({ name: aDeck.name, legendary: aDeck.legendary, cards: aDeck.cards });
      const db = JSON.stringify({ name: bDeck.name, legendary: bDeck.legendary, cards: bDeck.cards });
      const g = new k.Game(7, da, db);
      g.mulligan(0, 0);
      g.mulligan(1, 0);
      const v = JSON.parse(g.view(-1)) as { round: number };
      const snapshot = g.snapshot();
      const played = JSON.parse(g.botPlan("eager", 0, 1000)) as Plan;
      const better = JSON.parse(g.botPlan("random", 0, 2000)) as Plan;
      const legal = JSON.parse(g.legalPlays(0, "[]")) as Play[];
      const key = (p: Plan) => JSON.stringify(p);
      let third: Plan = [];
      for (const play of legal) {
        const cand = [play];
        if (key(cand) !== key(played) && key(cand) !== key(better)) {
          third = cand;
          break;
        }
      }
      if (!third.length && legal[0]) third = [legal[0]!];
      g.free();
      const n = 8;
      const finding: CoachFinding = {
        round: v.round,
        kind: "misplay",
        played,
        better,
        snapshot,
        playedWin: 0.49,
        betterWin: 0.82,
        diff: 0.33,
        se: 0.01,
        samples: n,
        playedSamples: Array.from({ length: n }, () => ({ v: 0.49, won: false, lost: false, end: 0.49 })),
        betterSamples: Array.from({ length: n }, () => ({ v: 0.82, won: false, lost: false, end: 0.82 })),
      };
      const delay = (ms: number) => new Promise((r) => setTimeout(r, ms));
      const c = new k.Coach({ seat: 0, deckInfo: "closed", workers: 1, limits });
      c.addTurn({ round: v.round, snapshot, plan: played });
      c.finish();
      for (let i = 0; i < 400 && c.chunksStarted === 0; i++) await delay(10);
      c.setPaused(false);
      const gp = c.grade(finding, third);
      await delay(40);
      c.setPaused(true);
      await gp;
      const chunksAtGradeEnd = c.chunksStarted;
      await delay(400);
      const chunksWhileHeld = c.chunksStarted;
      const doneWhileHeld = c.report().done;
      c.setPaused(false);
      const done = await new Promise<boolean>((resolve) => {
        const t = setTimeout(() => resolve(c.report().done), 60_000);
        c.onUpdate = (r) => {
          if (r.done) {
            clearTimeout(t);
            resolve(true);
          }
        };
        if (c.report().done) {
          clearTimeout(t);
          resolve(true);
        }
      });
      c.dispose();
      return { chunksAtGradeEnd, chunksWhileHeld, doneWhileHeld, done };
    }, REVIEW_WHILE_GRADE);
    expect(out.chunksWhileHeld).toBe(out.chunksAtGradeEnd);
    expect(out.doneWhileHeld).toBe(false);
    expect(out.done).toBe(true);
  });

  test("onProgress reports after every finished chunk", async ({ page }) => {
    await installCoachHook(page, SAMPLE_GRADE, 1);
    await boot(page);
    const ticks = await page.evaluate(async (limits) => {
      const k = (window as unknown as { __kestrel: Kestrel }).__kestrel;
      const aDeck = k.catalog.decks.find((d) => d.file === "three-pigs.json")!;
      const bDeck = k.catalog.decks.find((d) => d.file === "king-arthur.json")!;
      const da = JSON.stringify({ name: aDeck.name, legendary: aDeck.legendary, cards: aDeck.cards });
      const db = JSON.stringify({ name: bDeck.name, legendary: bDeck.legendary, cards: bDeck.cards });
      const g = new k.Game(7, da, db);
      g.mulligan(0, 0);
      g.mulligan(1, 0);
      const v = JSON.parse(g.view(-1)) as { round: number };
      const snapshot = g.snapshot();
      const played = JSON.parse(g.botPlan("eager", 0, 1000)) as Plan;
      const better = JSON.parse(g.botPlan("random", 0, 2000)) as Plan;
      const legal = JSON.parse(g.legalPlays(0, "[]")) as Play[];
      const key = (p: Plan) => JSON.stringify(p);
      let third: Plan = [];
      for (const play of legal) {
        const cand = [play];
        if (key(cand) !== key(played) && key(cand) !== key(better)) {
          third = cand;
          break;
        }
      }
      if (!third.length && legal[0]) third = [legal[0]!];
      g.free();
      const n = limits.confirmSamples ?? 12;
      const finding: CoachFinding = {
        round: v.round,
        kind: "misplay",
        played,
        better,
        snapshot,
        playedWin: 0.49,
        betterWin: 0.82,
        diff: 0.33,
        se: 0.01,
        samples: n,
        playedSamples: Array.from({ length: n }, () => ({ v: 0.49, won: false, lost: false, end: 0.49 })),
        betterSamples: Array.from({ length: n }, () => ({ v: 0.82, won: false, lost: false, end: 0.82 })),
      };
      const c = new k.Coach({ seat: 0, deckInfo: "closed", workers: 1, limits });
      const progress: { done: number; total: number }[] = [];
      await c.grade(finding, third, (done, total) => progress.push({ done, total }));
      c.dispose();
      return progress;
    }, SAMPLE_GRADE);

    expect(ticks.length).toBeGreaterThan(0);
    const totals = new Set(ticks.map((t) => t.total));
    expect(totals.size).toBe(1);
    const total = ticks[0]!.total;
    expect(total).toBe(SAMPLE_GRADE.confirmSamples);
    for (let i = 1; i < ticks.length; i++) {
      expect(ticks[i]!.done, `tick ${i}`).toBeGreaterThan(ticks[i - 1]!.done);
    }
    expect(ticks[ticks.length - 1]!.done).toBe(total);
    expect(ticks.some((t) => t.done > 0 && t.done < total)).toBe(true);
  });

  test("go back during checking: list shows checking then result badge without a click", async ({ page }) => {
    await installCoachHook(page, LEAVE_GRADE, 1);
    await boot(page);
    await startVsBot(page, { seed: "3" });
    await playUntilOutcome(page);
    await overlaySamplingFinding(page, LEAVE_GRADE.confirmSamples ?? 24);
    await page.locator(".coach-play-again").click();
    if (await page.locator("#keepAllBtn").isVisible()) {
      await keepAll(page);
      await passIfNeeded(page);
    }
    await expect(page.locator("#readyBtn")).toBeVisible({ timeout: 15_000 });
    await readyEmpty(page);
    await expect(page.locator("#coachGrade")).toContainText("Checking your move");
    await expect(page.locator("#coachGradeBack")).toBeVisible();
    await page.locator("#coachGradeBack").click();
    await expect(page.locator("#outcomeScreen")).toBeVisible();
    await expect(page.locator("#coachPanel")).toBeVisible();
    await expect(page.locator(".coach-retry-badge")).toHaveText("Retry: checking…");
    await expect(page.locator("#coachGrade")).toBeHidden();
    await expect(page.locator(".coach-retry-badge")).toHaveText(
      /Retry: (right move|even better|better than before|still costly|missed the win again), \d+%/,
      { timeout: 120_000 },
    );
  });

  test("dismiss during checking, then go back: list still shows the badge", async ({ page }) => {
    await installCoachHook(page, LEAVE_GRADE, 1);
    await boot(page);
    await startVsBot(page, { seed: "3" });
    await playUntilOutcome(page);
    await overlaySamplingFinding(page, LEAVE_GRADE.confirmSamples ?? 24);
    await page.locator(".coach-play-again").click();
    if (await page.locator("#keepAllBtn").isVisible()) {
      await keepAll(page);
      await passIfNeeded(page);
    }
    await expect(page.locator("#readyBtn")).toBeVisible({ timeout: 15_000 });
    await readyEmpty(page);
    await expect(page.locator("#coachGrade")).toContainText("Checking your move");
    await expect(page.locator("#coachGradeDismiss")).toBeVisible();
    await page.locator("#coachGradeDismiss").click();
    await expect(page.locator("#coachGrade")).toBeHidden();
    await page.locator("#backToReviewBtn").click();
    await expect(page.locator("#outcomeScreen")).toBeVisible();
    await expect(page.locator("#coachPanel")).toBeVisible();
    await expect(page.locator(".coach-retry-badge")).toHaveText(
      /Retry: (checking…|right move,.+|even better,.+|better than before,.+|still costly,.+|missed the win again,.+)/,
      { timeout: 120_000 },
    );
    await expect(page.locator("#coachGrade")).toBeHidden();
  });
});
