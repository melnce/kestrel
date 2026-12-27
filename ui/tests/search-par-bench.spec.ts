import { expect, test } from "@playwright/test";
import * as fs from "node:fs";
import { boot } from "./helpers.ts";

type Kestrel = {
  Game: {
    new (seed: string, da: string, db: string): {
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

test("measure botPlan strongest helper scaling", async ({ page }) => {
  test.skip(!process.env.MEASURE_PAR, "set MEASURE_PAR=1 to record helper timings");
  test.setTimeout(900_000);
  await boot(page);
  const cores = await page.evaluate(() => navigator.hardwareConcurrency || 0);
  const helperSets = (process.env.MEASURE_HELPERS
    ? process.env.MEASURE_HELPERS.split(",").map(Number)
    : [0, 2, 4]
  ).filter((h) => h === 0 || h <= cores);
  const top2Modes = process.env.MEASURE_TOP2_ONLY === "1" ? [true] : [false, true];
  const out: Record<string, unknown> = {
    cores,
    isolated: await page.evaluate(() => window.crossOriginIsolated),
    note: "30 strongest decisions walking real games (p0 strongest, p1 greedy); ?top2=0 vs default/?top2=1",
  };
  for (const top2 of top2Modes) {
    const label = top2 ? "top2" : "today";
    out[label] = {};
    for (const h of helperSets) {
      await page.evaluate(
        ({ h, top2 }) => {
          const w = window as unknown as { __kestrelHelpers?: number; __kestrelTop2?: boolean };
          w.__kestrelHelpers = h;
          w.__kestrelTop2 = top2;
          const u = new URL(location.href);
          u.searchParams.delete("bigsearch");
          if (top2) u.searchParams.set("top2", "1");
          else u.searchParams.set("top2", "0");
          history.replaceState(null, "", u);
        },
        { h, top2 },
      );
      const times: number[] = [];
      let firstMs = 0;
      let gameSeed = 100;
      await page.evaluate(async ({ want, startSeed }) => {
        const k = (window as unknown as { __kestrel: Kestrel }).__kestrel;
        const cat = k.catalog;
        const deckJson = (d: (typeof cat.decks)[0]) =>
          JSON.stringify({ name: d.name, legendary: d.legendary, cards: d.cards });
        const da = deckJson(cat.decks.find((d) => d.name.toLowerCase().includes("pigs")) ?? cat.decks[0]!);
        const db = deckJson(
          cat.decks.find((d) => d.name.toLowerCase().includes("arthur")) ?? cat.decks[1] ?? cat.decks[0]!,
        );
        const times: number[] = [];
        let seed = startSeed;
        const newGame = (s: number) => {
          const g = new k.Game(String(s), da, db);
          g.setDeckInfo("closed");
          for (let p = 0; p < 2; p++) {
            try {
              g.mulligan(p, g.botMulligan("strongest", p, s + p));
            } catch {
              g.mulligan(p, 0);
            }
          }
          return g;
        };
        let g = newGame(seed);
        while (times.length < want) {
          const v = JSON.parse(g.view(0)) as { phase: string };
          if (v.phase !== "Plan") {
            g.free();
            seed += 1;
            g = newGame(seed);
            continue;
          }
          const snap = g.snapshot();
          const t0 = performance.now();
          const pa = await k.workerPlan(snap, "strongest", 0, seed * 1000 + times.length, "closed");
          times.push(performance.now() - t0);
          const pb = g.botPlan("greedy", 1, seed * 1000 + times.length + 9);
          g.resolve(pa, pb);
        }
        g.free();
        (window as unknown as { __kestrelBenchTimes?: number[] }).__kestrelBenchTimes = times;
      }, { want: 30, startSeed: gameSeed });
      const timesPage = await page.evaluate(
        () => (window as unknown as { __kestrelBenchTimes?: number[] }).__kestrelBenchTimes ?? [],
      );
      times.push(...timesPage);
      firstMs = times[0] ?? 0;
      const status = await page.evaluate(async () => {
        const k = (window as unknown as { __kestrel: Kestrel }).__kestrel;
        return k.workerParStatus();
      });
      const leafJobsPerDecision =
        status.decisions > 0 ? status.leafJobs / status.decisions : 0;
      const meanMs = stats(times).mean;
      (out[label] as Record<string, unknown>)[`helpers=${h}`] = {
        ...stats(times),
        firstMs,
        status,
        batchesPerDecision:
          status.decisions > 0 ? status.batches / status.decisions : 0,
        medianBatch: status.medianBatch,
        leafJobsPerDecision,
        leafMedian: status.leafMedian,
        msPerLeafJob: leafJobsPerDecision > 0 ? meanMs / leafJobsPerDecision : 0,
      };
      gameSeed += 50;
    }
  }
  const path = "/opt/cursor/artifacts/search-par-bench.json";
  fs.mkdirSync("/opt/cursor/artifacts", { recursive: true });
  fs.writeFileSync(path, JSON.stringify(out, null, 2));
  console.log(JSON.stringify(out, null, 2));
  expect(out.isolated).toBe(true);
});
