import { expect, test, type Page } from "@playwright/test";
import { boot } from "./helpers.ts";

type Plan = unknown[];

type CoachReport = {
  findings: {
    round: number;
    kind: "missed-win" | "misplay";
    played: Plan;
    better: Plan;
    snapshot: string;
    playedWin: number;
    betterWin: number;
    diff: number;
    se: number;
    samples: number;
  }[];
  turns: { round: number; win: number | null }[];
  checked: number;
  total: number;
  done: boolean;
};

type CoachLimits = {
  candidateRuns?: number;
  screenBatch?: number;
  screenMax?: number;
  confirmSamples?: number;
  maxAlts?: number;
  shortlistMax?: number;
  horizonScreen?: number;
  horizonConfirm?: number;
  chunk?: number;
  failChunks?: number;
  failInit?: boolean;
};

type CoachInst = {
  addTurn: (t: { round: number; snapshot: string; plan: Plan }) => void;
  dropFrom: (round: number) => void;
  setPaused: (on: boolean) => void;
  finish: () => void;
  report: () => CoachReport;
  dispose: () => void;
  chunksStarted: number;
  workerCount: number;
  onUpdate: ((r: CoachReport) => void) | null;
};

type Kestrel = {
  Game: {
    new (seed: number | string, da: string, db: string): GameHandle;
    fromSnapshot: (json: string) => GameHandle;
    fromRecord: (json: string, n: number) => GameHandle;
  };
  catalog: {
    decks: { file: string; name: string; legendary: string; cards: string[] }[];
  };
  Coach: new (opts: {
    seat: 0 | 1;
    deckInfo: "open" | "closed";
    workers?: number;
    limits?: CoachLimits;
  }) => CoachInst;
  coachReview: (
    recordJson: string,
    seat: 0 | 1,
    deckInfo: "open" | "closed",
    workers?: number,
    limits?: CoachLimits,
  ) => Promise<CoachReport>;
};

type GameHandle = {
  snapshot: () => string;
  view: (v: number) => string;
  mulligan: (p: number, mask: number) => void;
  botPlan: (policy: string, p: number, seed: number) => string;
  resolve: (a: string, b: string) => string;
  record: () => string;
  free: () => void;
  validate: (p: number, planJson: string) => number;
};

const FAST: CoachLimits = {
  candidateRuns: 1,
  screenBatch: 4,
  screenMax: 4,
  confirmSamples: 4,
  chunk: 4,
  horizonScreen: 0,
  horizonConfirm: 0,
};

async function kestrel(page: Page): Promise<void> {
  await boot(page);
  await expect(page.locator("#startScreen")).toBeVisible();
}

test.describe("coach core", () => {
  test.describe.configure({ timeout: 55_000 });

  test("report is identical with 1 and 3 workers", async ({ page }) => {
    await kestrel(page);
    const { r1, r3, t1, t3 } = await page.evaluate(async (fast) => {
      const k = (window as unknown as { __kestrel: Kestrel }).__kestrel;
      const a = k.catalog.decks.find((d) => d.file === "three-pigs.json")!;
      const b = k.catalog.decks.find((d) => d.file === "king-arthur.json")!;
      const da = JSON.stringify({ name: a.name, legendary: a.legendary, cards: a.cards });
      const db = JSON.stringify({ name: b.name, legendary: b.legendary, cards: b.cards });
      const g = new k.Game(7, da, db);
      g.mulligan(0, 0);
      g.mulligan(1, 0);
      {
        const pa = g.botPlan("eager", 0, 1000);
        const pb = g.botPlan("random", 1, 2000);
        g.resolve(pa, pb);
      }
      const rec = g.record();
      g.free();
      const t0 = performance.now();
      const r1 = await k.coachReview(rec, 0, "closed", 1, fast);
      const t1 = performance.now() - t0;
      const t2 = performance.now();
      const r3 = await k.coachReview(rec, 0, "closed", 3, fast);
      const t3 = performance.now() - t2;
      return { r1, r3, t1, t3 };
    }, FAST);
    expect(r1.done).toBe(true);
    expect(r3.done).toBe(true);
    expect(r1).toEqual(r3);
    console.log(`coachReview short eager game (fast limits): 1 worker ${t1.toFixed(0)} ms, 3 workers ${t3.toFixed(0)} ms`);
  });

  test("dropFrom forgets that round and later ones", async ({ page }) => {
    await kestrel(page);
    const report = await page.evaluate(async (fast) => {
      const k = (window as unknown as { __kestrel: Kestrel }).__kestrel;
      const a = k.catalog.decks.find((d) => d.file === "three-pigs.json")!;
      const b = k.catalog.decks.find((d) => d.file === "king-arthur.json")!;
      const da = JSON.stringify({ name: a.name, legendary: a.legendary, cards: a.cards });
      const db = JSON.stringify({ name: b.name, legendary: b.legendary, cards: b.cards });
      const g = new k.Game(9, da, db);
      g.mulligan(0, 0);
      g.mulligan(1, 0);
      const turns: { round: number; snapshot: string; plan: Plan }[] = [];
      for (let i = 0; i < 3; i++) {
        const v = JSON.parse(g.view(-1)) as { phase: string; round: number };
        if (v.phase !== "Plan") break;
        const snapshot = g.snapshot();
        const pa = g.botPlan("eager", 0, 3000 + i);
        const pb = g.botPlan("random", 1, 4000 + i);
        turns.push({ round: v.round, snapshot, plan: JSON.parse(pa) as Plan });
        g.resolve(pa, pb);
      }
      g.free();
      const dropRound = turns[1]?.round ?? 2;
      const c = new k.Coach({ seat: 0, deckInfo: "closed", workers: 2, limits: fast });
      const done = new Promise<CoachReport>((resolve) => {
        c.onUpdate = (r) => {
          if (r.done) resolve(r);
        };
      });
      for (const t of turns) c.addTurn(t);
      for (let i = 0; i < 80 && c.chunksStarted === 0; i++) {
        await new Promise((r) => setTimeout(r, 25));
      }
      c.dropFrom(dropRound);
      c.finish();
      const report = await done;
      c.dispose();
      return { report, dropRound, kept: turns.filter((t) => t.round < dropRound).map((t) => t.round) };
    }, FAST);
    expect(report.report.done).toBe(true);
    expect(report.report.turns.every((t) => t.round < report.dropRound)).toBe(true);
    expect(report.report.findings.every((f) => f.round < report.dropRound)).toBe(true);
    expect(report.report.turns.map((t) => t.round)).toEqual(report.kept);
  });

  test("paused holds chunks and continues after unpausing", async ({ page }) => {
    await kestrel(page);
    const out = await page.evaluate(async (fast) => {
      const k = (window as unknown as { __kestrel: Kestrel }).__kestrel;
      const a = k.catalog.decks.find((d) => d.file === "three-pigs.json")!;
      const b = k.catalog.decks.find((d) => d.file === "king-arthur.json")!;
      const da = JSON.stringify({ name: a.name, legendary: a.legendary, cards: a.cards });
      const db = JSON.stringify({ name: b.name, legendary: b.legendary, cards: b.cards });
      const g = new k.Game(3, da, db);
      g.mulligan(0, 0);
      g.mulligan(1, 0);
      const v = JSON.parse(g.view(-1)) as { round: number };
      const turn = { round: v.round, snapshot: g.snapshot(), plan: JSON.parse(g.botPlan("eager", 0, 1)) as Plan };
      g.free();
      const c = new k.Coach({ seat: 0, deckInfo: "closed", workers: 1, limits: fast });
      c.setPaused(true);
      c.addTurn(turn);
      await new Promise((r) => setTimeout(r, 400));
      const pausedChunks = c.chunksStarted;
      const done = new Promise<CoachReport>((resolve) => {
        c.onUpdate = (r) => {
          if (r.done) resolve(r);
        };
      });
      c.setPaused(false);
      for (let i = 0; i < 80 && c.chunksStarted === 0; i++) {
        await new Promise((r) => setTimeout(r, 25));
      }
      const after = c.chunksStarted;
      c.finish();
      const report = await done;
      c.dispose();
      return { pausedChunks, after, done: report.done };
    }, FAST);
    expect(out.pausedChunks).toBe(0);
    expect(out.after).toBeGreaterThan(0);
    expect(out.done).toBe(true);
  });

  test("constructed lethal vs pass is a missed-win", async ({ page }) => {
    await kestrel(page);
    const report = await page.evaluate(async (fast) => {
      const k = (window as unknown as { __kestrel: Kestrel }).__kestrel;
      const a = k.catalog.decks.find((d) => d.file === "three-pigs.json")!;
      const b = k.catalog.decks.find((d) => d.file === "king-arthur.json")!;
      const da = JSON.stringify({ name: a.name, legendary: a.legendary, cards: a.cards });
      const db = JSON.stringify({ name: b.name, legendary: b.legendary, cards: b.cards });
      const g = new k.Game(1, da, db);
      g.mulligan(0, 0);
      g.mulligan(1, 0);
      const snap = JSON.parse(g.snapshot()) as {
        cards: string[];
        state: {
          board: unknown;
          next_uid: number;
          played_this_round: boolean[][];
          played_chars_this_round: unknown[];
          players: {
            hand: unknown[];
            mana: number;
            destroyed: number;
            barriers: { hp: number }[];
          }[];
        };
      };
      g.free();
      const ls = snap.cards.indexOf("lightning-strike");
      if (ls < 0) throw new Error("no lightning-strike in snapshot vocab");
      snap.state.board = [
        [
          [null, null, null],
          [null, null, null],
          [null, null, null],
        ],
        [
          [null, null, null],
          [null, null, null],
          [null, null, null],
        ],
      ];
      snap.state.played_chars_this_round = [];
      snap.state.played_this_round = [
        [false, false, false],
        [false, false, false],
      ];
      const uid = snap.state.next_uid + 1;
      snap.state.next_uid = uid;
      snap.state.players[0]!.hand = [
        {
          uid,
          card: ls,
          cost_delta: 0,
          temporary: false,
          discard_before_combat: null,
          muted: false,
        },
      ];
      snap.state.players[1]!.hand = [];
      snap.state.players[0]!.mana = 10;
      snap.state.players[1]!.mana = 0;
      snap.state.players[1]!.destroyed = 1;
      snap.state.players[1]!.barriers[0]!.hp = 1;
      const snapshot = JSON.stringify(snap);
      const c = new k.Coach({
        seat: 0,
        deckInfo: "closed",
        workers: 1,
        limits: { ...fast, candidateRuns: 3, screenMax: 8, screenBatch: 8, confirmSamples: 8 },
      });
      const done = new Promise<CoachReport>((resolve) => {
        c.onUpdate = (r) => {
          if (r.done) resolve(r);
        };
      });
      c.addTurn({ round: 1, snapshot, plan: [] });
      c.finish();
      const report = await done;
      c.dispose();
      return report;
    }, FAST);
    expect(report.done).toBe(true);
    expect(report.findings.some((f) => f.kind === "missed-win")).toBeTruthy();
  });

  test("worker error does not reject and still reaches done", async ({ page }) => {
    await kestrel(page);
    const report = await page.evaluate(async (fast) => {
      const k = (window as unknown as { __kestrel: Kestrel }).__kestrel;
      const a = k.catalog.decks.find((d) => d.file === "three-pigs.json")!;
      const b = k.catalog.decks.find((d) => d.file === "king-arthur.json")!;
      const da = JSON.stringify({ name: a.name, legendary: a.legendary, cards: a.cards });
      const db = JSON.stringify({ name: b.name, legendary: b.legendary, cards: b.cards });
      const g = new k.Game(4, da, db);
      g.mulligan(0, 0);
      g.mulligan(1, 0);
      const v = JSON.parse(g.view(-1)) as { round: number };
      const turn = { round: v.round, snapshot: g.snapshot(), plan: [] as Plan };
      g.free();
      const c = new k.Coach({
        seat: 0,
        deckInfo: "closed",
        workers: 1,
        limits: { ...fast, failChunks: 1 },
      });
      const done = new Promise<CoachReport>((resolve) => {
        c.onUpdate = (r) => {
          if (r.done) resolve(r);
        };
      });
      c.addTurn(turn);
      c.finish();
      const report = await Promise.race([
        done,
        new Promise<CoachReport>((_, reject) => setTimeout(() => reject(new Error("hung")), 20_000)),
      ]);
      c.dispose();
      return report;
    }, FAST);
    expect(report.done).toBe(true);
    expect(report.checked).toBe(report.total);
  });

  test("init failure reaches done within 3s", async ({ page }) => {
    await kestrel(page);
    const out = await page.evaluate(async (fast) => {
      const k = (window as unknown as { __kestrel: Kestrel }).__kestrel;
      const a = k.catalog.decks.find((d) => d.file === "three-pigs.json")!;
      const b = k.catalog.decks.find((d) => d.file === "king-arthur.json")!;
      const da = JSON.stringify({ name: a.name, legendary: a.legendary, cards: a.cards });
      const db = JSON.stringify({ name: b.name, legendary: b.legendary, cards: b.cards });
      const g = new k.Game(5, da, db);
      g.mulligan(0, 0);
      g.mulligan(1, 0);
      const v = JSON.parse(g.view(-1)) as { round: number };
      const turn = { round: v.round, snapshot: g.snapshot(), plan: [] as Plan };
      g.free();
      const c = new k.Coach({
        seat: 0,
        deckInfo: "closed",
        workers: 2,
        limits: { ...fast, failInit: true },
      });
      const t0 = performance.now();
      const done = new Promise<CoachReport>((resolve) => {
        c.onUpdate = (r) => {
          if (r.done) resolve(r);
        };
      });
      c.addTurn(turn);
      c.finish();
      const report = await Promise.race([
        done,
        new Promise<CoachReport>((_, reject) => setTimeout(() => reject(new Error("hung")), 3_000)),
      ]);
      const ms = performance.now() - t0;
      c.dispose();
      return { report, ms };
    }, FAST);
    expect(out.report.done).toBe(true);
    expect(out.report.checked).toBe(out.report.total);
    expect(out.ms).toBeLessThan(3_000);
  });

  test("starts half the pool before finish and the rest after", async ({ page }) => {
    await kestrel(page);
    const out = await page.evaluate(async (fast) => {
      const k = (window as unknown as { __kestrel: Kestrel }).__kestrel;
      const a = k.catalog.decks.find((d) => d.file === "three-pigs.json")!;
      const b = k.catalog.decks.find((d) => d.file === "king-arthur.json")!;
      const da = JSON.stringify({ name: a.name, legendary: a.legendary, cards: a.cards });
      const db = JSON.stringify({ name: b.name, legendary: b.legendary, cards: b.cards });
      const g = new k.Game(6, da, db);
      g.mulligan(0, 0);
      g.mulligan(1, 0);
      const v = JSON.parse(g.view(-1)) as { round: number };
      const turn = { round: v.round, snapshot: g.snapshot(), plan: [] as Plan };
      g.free();
      const c = new k.Coach({ seat: 0, deckInfo: "closed", workers: 4, limits: fast });
      c.setPaused(true);
      c.addTurn(turn);
      let before = 0;
      for (let i = 0; i < 120 && before < 2; i++) {
        await new Promise((r) => setTimeout(r, 25));
        before = c.workerCount;
      }
      const done = new Promise<CoachReport>((resolve) => {
        c.onUpdate = (r) => {
          if (r.done) resolve(r);
        };
      });
      c.finish();
      let after = before;
      for (let i = 0; i < 120 && after < 4; i++) {
        await new Promise((r) => setTimeout(r, 25));
        after = Math.max(after, c.workerCount);
      }
      const report = await done;
      const afterDone = c.workerCount;
      const stillReadable = c.report();
      c.dispose();
      return { before, after, afterDone, done: report.done, stillDone: stillReadable.done };
    }, FAST);
    expect(out.before).toBe(2);
    expect(out.after).toBe(4);
    expect(out.afterDone).toBe(0);
    expect(out.done).toBe(true);
    expect(out.stillDone).toBe(true);
  });

  test("dropFrom before finish does not terminate workers", async ({ page }) => {
    await kestrel(page);
    const out = await page.evaluate(async (fast) => {
      const k = (window as unknown as { __kestrel: Kestrel }).__kestrel;
      const a = k.catalog.decks.find((d) => d.file === "three-pigs.json")!;
      const b = k.catalog.decks.find((d) => d.file === "king-arthur.json")!;
      const da = JSON.stringify({ name: a.name, legendary: a.legendary, cards: a.cards });
      const db = JSON.stringify({ name: b.name, legendary: b.legendary, cards: b.cards });
      const g = new k.Game(8, da, db);
      g.mulligan(0, 0);
      g.mulligan(1, 0);
      const v = JSON.parse(g.view(-1)) as { round: number };
      const turn = { round: v.round, snapshot: g.snapshot(), plan: [] as Plan };
      g.free();
      const c = new k.Coach({ seat: 0, deckInfo: "closed", workers: 2, limits: fast });
      c.setPaused(true);
      c.addTurn(turn);
      for (let i = 0; i < 120 && c.workerCount < 1; i++) {
        await new Promise((r) => setTimeout(r, 25));
      }
      const beforeDrop = c.workerCount;
      c.dropFrom(turn.round);
      await new Promise((r) => setTimeout(r, 200));
      const afterDrop = c.workerCount;
      const mid = c.report();
      const done = new Promise<CoachReport>((resolve) => {
        c.onUpdate = (r) => {
          if (r.done) resolve(r);
        };
      });
      c.finish();
      const report = await done;
      const afterDone = c.workerCount;
      const readable = c.report();
      c.dispose();
      return { beforeDrop, afterDrop, midDone: mid.done, report, afterDone, readable };
    }, FAST);
    expect(out.beforeDrop).toBeGreaterThan(0);
    expect(out.afterDrop).toBe(out.beforeDrop);
    expect(out.midDone).toBe(false);
    expect(out.report.done).toBe(true);
    expect(out.afterDone).toBe(0);
    expect(out.readable.done).toBe(true);
    expect(out.readable.total).toBe(0);
  });

  test("invalid actual-plan tail is trimmed and still screened", async ({ page }) => {
    await kestrel(page);
    const out = await page.evaluate(async (fast) => {
      const k = (window as unknown as { __kestrel: Kestrel }).__kestrel;
      const a = k.catalog.decks.find((d) => d.file === "three-pigs.json")!;
      const b = k.catalog.decks.find((d) => d.file === "king-arthur.json")!;
      const da = JSON.stringify({ name: a.name, legendary: a.legendary, cards: a.cards });
      const db = JSON.stringify({ name: b.name, legendary: b.legendary, cards: b.cards });
      const g = new k.Game(11, da, db);
      g.mulligan(0, 0);
      g.mulligan(1, 0);
      const v = JSON.parse(g.view(-1)) as { round: number };
      const snapshot = g.snapshot();
      const plan = JSON.parse(g.botPlan("eager", 0, 11)) as Plan;
      if (!plan.length) throw new Error("eager plan was empty");
      const bad: Plan = [
        ...plan,
        { play: "spell", hand: 9_999_999, targets: [], choices: [] },
      ];
      const chk = k.Game.fromSnapshot(snapshot);
      const idx = chk.validate(0, JSON.stringify(bad));
      chk.free();
      g.free();
      const run = async (p: Plan) => {
        const c = new k.Coach({ seat: 0, deckInfo: "closed", workers: 1, limits: fast });
        const done = new Promise<CoachReport>((resolve) => {
          c.onUpdate = (r) => {
            if (r.done) resolve(r);
          };
        });
        c.addTurn({ round: v.round, snapshot, plan: p });
        c.finish();
        const report = await done;
        c.dispose();
        return report;
      };
      const good = await run(plan);
      const trimmed = await run(bad);
      return { idx, good, trimmed };
    }, FAST);
    expect(out.idx).toBeGreaterThanOrEqual(0);
    expect(out.good.done).toBe(true);
    expect(out.trimmed.done).toBe(true);
    expect(out.trimmed).toEqual(out.good);
    expect(out.trimmed.checked).toBe(1);
  });
});
