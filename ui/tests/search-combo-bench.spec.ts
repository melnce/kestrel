import { expect, test } from "@playwright/test";
import * as fs from "node:fs";
import { boot } from "./helpers.ts";

type Kestrel = {
  Game: {
    new (
      seed: string,
      da: string,
      db: string,
    ): {
      snapshot: () => string;
      view: (v: number) => string;
      mulligan: (p: number, mask: number) => void;
      botMulligan: (policy: string, p: number, seed: number) => number;
      botPlan: (policy: string, p: number, seed: number) => string;
      resolve: (a: string, b: string) => string;
      free: () => void;
      setDeckInfo: (m: "open" | "closed") => void;
    };
  };
  catalog: {
    decks: { name: string; legendary: string; cards: string[] }[];
  };
  workerPlan: (
    snapshot: string,
    policy: string,
    player: number,
    seed: number,
    deckInfo: "open" | "closed",
  ) => Promise<string>;
  workerParStatus: () => Promise<{
    isolated: boolean;
    helpers: number;
    mode: string;
    opts: string;
    failCount: number;
    banned: boolean;
    batches: number;
    medianBatch: number;
    decisions: number;
    leafJobs: number;
    leafMedian: number;
    omJobs: number;
    omMs: number;
    maxJobs?: number;
    maxIntern?: number;
    maxJobsBytes?: number;
    maxWorldsBytes?: number;
    maxLeafJobs?: number;
    maxLeafBytes?: number;
    maxOmJobs?: number;
    maxOmBytes?: number;
    maxOmSlot?: number;
  }>;
};

function stats(ms: number[]): { n: number; median: number; mean: number; p95: number; max: number } {
  const xs = [...ms].sort((a, b) => a - b);
  const n = xs.length;
  const median = n % 2 ? xs[(n - 1) / 2]! : (xs[n / 2 - 1]! + xs[n / 2]!) / 2;
  const mean = xs.reduce((a, b) => a + b, 0) / n;
  const p95 = xs[Math.min(n - 1, Math.ceil(0.95 * n) - 1)]!;
  return { n, median, mean, p95, max: xs[n - 1]! };
}

test("measure botPlan strongest on 30 greedy-walk snapshots", async ({ page }) => {
  test.skip(!process.env.MEASURE_COMBO, "set MEASURE_COMBO=1 to record helper timings");
  test.setTimeout(14_400_000);
  const tNav = Date.now();
  await boot(page);
  const tBoot = Date.now() - tNav;
  const cores = await page.evaluate(() => navigator.hardwareConcurrency || 0);
  const helperSets = (process.env.MEASURE_HELPERS
    ? process.env.MEASURE_HELPERS.split(",").map(Number)
    : cores >= 8
      ? [0, 2, 4, 6]
      : [0, 2, 4]
  ).filter((h) => h === 0 || h <= Math.max(cores, 6));
  const snaps = await page.evaluate(async ({ want }) => {
    const k = (window as unknown as { __kestrel: Kestrel }).__kestrel;
    const cat = k.catalog;
    const deckJson = (d: (typeof cat.decks)[0]) =>
      JSON.stringify({ name: d.name, legendary: d.legendary, cards: d.cards });
    const da = deckJson(cat.decks.find((d) => d.name.toLowerCase().includes("pigs")) ?? cat.decks[0]!);
    const db = deckJson(
      cat.decks.find((d) => d.name.toLowerCase().includes("arthur")) ?? cat.decks[1] ?? cat.decks[0]!,
    );
    const snaps: { snap: string; seed: number }[] = [];
    let gameSeed = 5;
    const newGame = (s: number) => {
      const g = new k.Game(String(s), da, db);
      g.setDeckInfo("closed");
      for (let p = 0; p < 2; p++) {
        try {
          g.mulligan(p, g.botMulligan("greedy", p, s + p));
        } catch {
          g.mulligan(p, 0);
        }
      }
      return g;
    };
    let g = newGame(gameSeed);
    let rounds = 0;
    while (snaps.length < want) {
      const v = JSON.parse(g.view(0)) as { phase: string };
      if (v.phase !== "Plan" || rounds >= 6) {
        g.free();
        gameSeed += 2;
        rounds = 0;
        g = newGame(gameSeed);
        continue;
      }
      snaps.push({ snap: g.snapshot(), seed: gameSeed * 1000 + snaps.length });
      const pa = g.botPlan("greedy", 0, gameSeed * 1000 + snaps.length);
      const pb = g.botPlan("greedy", 1, gameSeed * 1000 + snaps.length + 9);
      g.resolve(pa, pb);
      rounds += 1;
    }
    g.free();
    return snaps;
  }, { want: 30 });
  expect(snaps.length).toBe(30);

  const oppmSets = (process.env.MEASURE_OPPM
    ? process.env.MEASURE_OPPM.split(",").map(Number)
    : [undefined]
  ).map((v) => (v != null && Number.isFinite(v) ? Math.floor(v) : undefined));
  const omownSets = (process.env.MEASURE_OMOWN
    ? process.env.MEASURE_OMOWN.split(",").map((s) => (s === "off" ? undefined : Number(s)))
    : [undefined]
  ).map((v) => (v != null && Number.isFinite(v) && (v === 0 || v === 1) ? v : undefined));
  console.log(
    `bootMs=${tBoot} cores=${cores} snaps=${snaps.length} helpers=${helperSets.join(",")} oppm=${oppmSets.map((p) => p ?? "off").join(",")} omown=${omownSets.map((p) => p ?? "off").join(",")}`,
  );
  const firstPlan = await page.evaluate(
    async ({ snap, seed }) => {
      const k = (window as unknown as { __kestrel: Kestrel }).__kestrel;
      const t0 = performance.now();
      await k.workerPlan(snap, "strongest", 0, seed, "closed");
      return performance.now() - t0;
    },
    { snap: snaps[0]!.snap, seed: snaps[0]!.seed },
  );

  const out: Record<string, unknown> = {
    label: process.env.MEASURE_LABEL ?? "branch",
    cores,
    nproc: Number(process.env.NPROC ?? 0),
    isolated: await page.evaluate(() => window.crossOriginIsolated),
    bootMs: tBoot,
    firstPlanMs: firstPlan,
    firstPossibleBotMoveMs: tBoot + firstPlan,
    opts: await page.evaluate(async () => {
      const k = (window as unknown as { __kestrel: Kestrel }).__kestrel;
      return (await k.workerParStatus()).opts;
    }),
    note: "30 greedy-walk snapshots (pigs vs Arthur, closed), then workerPlan(strongest) on those exact snaps",
  };

  for (const oppm of oppmSets) {
  for (const omown of omownSets) {
  const oppmKey =
    (oppm == null ? "oppm=off" : `oppm=${oppm}`) + (omown == null ? "" : `,omown=${omown}`);
  await page.evaluate((p) => {
    const w = window as unknown as { __kestrelOppm?: number };
    if (p == null) delete w.__kestrelOppm;
    else w.__kestrelOppm = p;
  }, oppm);
  await page.evaluate((v) => {
    const w = window as unknown as { __kestrelOmown?: number };
    if (v == null) delete w.__kestrelOmown;
    else w.__kestrelOmown = v;
  }, omown);
  const oppmOut: Record<string, unknown> = {};
  for (const h of helperSets) {
    await page.evaluate((helpers) => {
      (window as unknown as { __kestrelHelpers?: number }).__kestrelHelpers = helpers;
    }, h);
    const times: number[] = [];
    for (const s of snaps) {
      const dt = await page.evaluate(
        async ({ snap, seed }) => {
          const k = (window as unknown as { __kestrel: Kestrel }).__kestrel;
          const t0 = performance.now();
          await k.workerPlan(snap, "strongest", 0, seed, "closed");
          return performance.now() - t0;
        },
        { snap: s.snap, seed: s.seed },
      );
      times.push(dt);
      if (times.length === 1 || times.length === snaps.length || times.length % 5 === 0) {
        console.log(`${oppmKey} helpers=${h} ${times.length}/${snaps.length} last=${dt.toFixed(0)}ms`);
      }
    }
    const status = await page.evaluate(async () => {
      const k = (window as unknown as { __kestrel: Kestrel }).__kestrel;
      return k.workerParStatus();
    });
    let memory: unknown = null;
    if (h === 6 || (h === helperSets[helperSets.length - 1] && !helperSets.includes(6))) {
      memory = await page.evaluate(async () => {
        const perf = performance as unknown as {
          memory?: { usedJSHeapSize: number; totalJSHeapSize: number; jsHeapSizeLimit: number };
          measureUserAgentSpecificMemory?: () => Promise<unknown>;
        };
        const chrome = perf.memory
          ? {
              usedJSHeapSize: perf.memory.usedJSHeapSize,
              totalJSHeapSize: perf.memory.totalJSHeapSize,
              jsHeapSizeLimit: perf.memory.jsHeapSizeLimit,
            }
          : null;
        let ua: unknown = null;
        try {
          ua = perf.measureUserAgentSpecificMemory ? await perf.measureUserAgentSpecificMemory() : null;
        } catch (e) {
          ua = { error: String(e) };
        }
        return { chrome, ua };
      });
    }
    const leafJobsPerDecision = status.decisions > 0 ? status.leafJobs / status.decisions : 0;
    const wall = times.reduce((a, b) => a + b, 0);
    oppmOut[`helpers=${h}`] = {
      ...stats(times),
      status,
      leafJobsPerDecision,
      leafMedian: status.leafMedian,
      omJobs: status.omJobs,
      omMs: status.omMs,
      omShare: wall > 0 ? status.omMs / wall : 0,
      memory,
    };
  }
  out[oppmKey] = oppmOut;
  }
  }

  const path = `/opt/cursor/artifacts/search-combo-bench-${process.env.MEASURE_LABEL ?? "branch"}.json`;
  fs.mkdirSync("/opt/cursor/artifacts", { recursive: true });
  fs.writeFileSync(path, JSON.stringify(out, null, 2));
  console.log(JSON.stringify(out, null, 2));
  expect(out.isolated).toBe(true);
});
