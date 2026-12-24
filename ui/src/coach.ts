import { Game } from "../pkg/kestrel_wasm.js";
import type { Plan, RecordJson } from "./types.ts";
import CoachWorker from "./coach-worker.ts?worker";

export type CoachTurn = { round: number; snapshot: string; plan: Plan };

export type CoachSample = { v: number; won: boolean; lost: boolean; end?: number | null };

export type CoachFinding = {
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
  playedSamples?: CoachSample[];
  betterSamples?: CoachSample[];
};

export type CoachVerdict = "right" | "best" | "improved" | "costly" | "missed-again";

export type CoachGrade = {
  verdict: CoachVerdict;
  win: number;
  playedWin: number;
  betterWin: number;
  diffBetter: number;
  seBetter: number;
  diffPlayed: number;
  sePlayed: number;
};

export type CoachReport = {
  findings: CoachFinding[];
  turns: { round: number; win: number | null }[];
  checked: number;
  total: number;
  done: boolean;
};

export type CoachLimits = {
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

const CANDIDATE_RUNS = 3;
const SCREEN_BATCH = 16;
const SCREEN_MAX = 64;
const CONFIRM_SAMPLES = 128;
const MAX_ALTS = 5;
const SHORTLIST_MAX = 2;
const HORIZON_SCREEN = 2;
const HORIZON_CONFIRM = 3;
const CHUNK = 4;
const DROP_MARGIN = 0.04;
const SCREEN_DIFF = 0.05;
const SCREEN_SE_K = 2;
const CONFIRM_DIFF = 0.05;
const CONFIRM_SE_K = 2.5;
const CONFIRM_END = 0.05;
const MISSED_WIN_SCREEN_BETTER = 0.95;
const MISSED_WIN_SCREEN_PLAYED = 0.9;
const MISSED_WIN_CONFIRM_BETTER = 0.98;
const MISSED_WIN_CONFIRM_PLAYED = 0.9;
const UPDATE_MS = 250;
const MAX_WORKERS = 6;
const STAGE_CAND = 1;
const STAGE_SCREEN = 2;
export const STAGE_CONFIRM = 3;
const GOLDEN = 0x9e3779b97f4a7c15n;

export type CoachOpts = {
  seat: 0 | 1;
  deckInfo: "open" | "closed";
  workers?: number;
  limits?: CoachLimits;
};

type Sample = CoachSample;
type Cand = { plan: Plan; mix: number };
type Phase = "cand" | "screen" | "confirm" | "done";

type TurnWork = {
  id: number;
  round: number;
  snapshot: string;
  plan: Plan;
  phase: Phase;
  candDispatched: number;
  candDone: number;
  cands: Cand[];
  plans: Plan[];
  rows: Sample[][];
  n: number;
  batchStart: number;
  batchSize: number;
  batchDispatched: number;
  inflight: number;
  missedWin: boolean;
  screenedDiff: number;
  screenWin: number | null;
  finding: CoachFinding | null;
};

type SamplesBody = {
  type: "samples";
  snapshot: string;
  p: number;
  plansJson: string;
  seed: string;
  first: number;
  count: number;
  horizon: number;
  full: boolean;
  deckInfo: "open" | "closed";
};

type CandBody = {
  type: "candidates";
  snapshot: string;
  p: number;
  seed: string;
  deckInfo: "open" | "closed";
};

type Job = {
  id: number;
  turnId: number;
  attempt: number;
  fail: boolean;
  slot: WorkerSlot | null;
  msg: CandBody | SamplesBody;
};

type GradeRun = {
  id: number;
  token: number;
  snapshot: string;
  plan: Plan;
  plans: Plan[];
  rows: Sample[][];
  n: number;
  batchStart: number;
  batchSize: number;
  batchDispatched: number;
  inflight: number;
  progressed: number;
  seed: string;
  count: number;
  horizon: number;
  full: boolean;
  onProgress?: (done: number, total: number) => void;
  resolve: (rows: Sample[]) => void;
  reject: (e: Error) => void;
  settled: boolean;
};

type WorkerSlot = { w: Worker; ready: boolean; busy: boolean; dead: boolean };

function clamp(n: number, lo: number, hi: number): number {
  return Math.max(lo, Math.min(hi, n));
}

function planKey(p: Plan): string {
  return JSON.stringify(p);
}

function abortError(): Error {
  const e = new Error("grade aborted");
  e.name = "AbortError";
  return e;
}

function filledCount(rows: Sample[], count: number): number {
  let n = 0;
  for (let i = 0; i < count; i++) if (rows[i]) n += 1;
  return n;
}

function mean(xs: number[]): number {
  if (!xs.length) return 0;
  return xs.reduce((a, b) => a + b, 0) / xs.length;
}

function se(xs: number[]): number {
  const n = xs.length;
  if (n < 2) return 0;
  const m = mean(xs);
  let v = 0;
  for (const x of xs) v += (x - m) * (x - m);
  return Math.sqrt(v / (n * (n - 1)));
}

function rate(rows: Sample[], n: number, key: "won" | "lost"): number {
  if (n <= 0) return 0;
  let k = 0;
  for (let i = 0; i < n; i++) if (rows[i]?.[key]) k += 1;
  return k / n;
}

function sliceN(rows: Sample[], n: number): Sample[] {
  return rows.slice(0, n);
}

function samplesEqual(a: Sample[], b: Sample[], n: number): boolean {
  for (let i = 0; i < n; i++) {
    const x = a[i];
    const y = b[i];
    if (!x || !y) return false;
    if (x.v !== y.v || x.won !== y.won || x.lost !== y.lost) return false;
  }
  return n > 0;
}

export function stageSeed(round: number, stage: number, extra = 0): string {
  const r = BigInt(round + 1);
  const s = BigInt(stage);
  const e = BigInt(extra);
  const MASK = 0xffffffffffffffffn;
  return (((r * GOLDEN) ^ (s << 32n) ^ e) & MASK).toString();
}

export function gradeVerdict(input: {
  kind: CoachFinding["kind"];
  wonRate: number;
  diffBetter: number;
  seBetter: number;
  diffPlayed: number;
  sePlayed: number;
}): CoachVerdict {
  if (input.kind === "missed-win") {
    return input.wonRate >= MISSED_WIN_CONFIRM_BETTER ? "right" : "missed-again";
  }
  if (input.diffBetter >= CONFIRM_DIFF && input.diffBetter >= CONFIRM_SE_K * input.seBetter) return "best";
  if (input.diffBetter > -CONFIRM_DIFF) return "right";
  if (input.diffPlayed >= CONFIRM_DIFF && input.diffPlayed >= 2 * input.sePlayed) return "improved";
  return "costly";
}

export class Coach {
  onUpdate: ((r: CoachReport) => void) | null = null;
  chunksStarted = 0;

  private seat: 0 | 1;
  private deckInfo: "open" | "closed";
  private poolSize: number;
  private limits: Required<CoachLimits>;
  private turns: TurnWork[] = [];
  private nextTurnId = 1;
  private nextJobId = 1;
  private workers: WorkerSlot[] = [];
  private module: WebAssembly.Module | null = null;
  private starting: Promise<void> | null = null;
  private paused = false;
  private finished = false;
  private disposed = false;
  private lastNotify = 0;
  private notifyTimer = 0;
  private pending = new Map<number, Job>();
  private retryQueue: Job[] = [];
  private failLeft: number;
  private failInit: boolean;
  private startFails = 0;
  private giveUpStarts = false;
  private noWorkers = false;
  private workersStopped = false;
  private grading = false;
  private gradeRun: GradeRun | null = null;
  private gradeGen = 0;
  lastGradeRows: CoachSample[] | null = null;

  constructor(opts: CoachOpts) {
    this.seat = opts.seat;
    this.deckInfo = opts.deckInfo;
    const hw =
      typeof navigator !== "undefined" && navigator.hardwareConcurrency
        ? navigator.hardwareConcurrency
        : 4;
    const auto = clamp(hw - 2, 1, MAX_WORKERS);
    this.poolSize = opts.workers != null ? clamp(Math.floor(opts.workers), 1, MAX_WORKERS) : auto;
    const L = opts.limits ?? {};
    this.limits = {
      candidateRuns: L.candidateRuns ?? CANDIDATE_RUNS,
      screenBatch: L.screenBatch ?? SCREEN_BATCH,
      screenMax: L.screenMax ?? SCREEN_MAX,
      confirmSamples: L.confirmSamples ?? CONFIRM_SAMPLES,
      maxAlts: L.maxAlts ?? MAX_ALTS,
      shortlistMax: L.shortlistMax ?? SHORTLIST_MAX,
      horizonScreen: L.horizonScreen ?? HORIZON_SCREEN,
      horizonConfirm: L.horizonConfirm ?? HORIZON_CONFIRM,
      chunk: L.chunk ?? CHUNK,
      failChunks: L.failChunks ?? 0,
      failInit: L.failInit ?? false,
    };
    this.failLeft = this.limits.failChunks;
    this.failInit = this.limits.failInit;
  }

  get workerCount(): number {
    return this.workers.filter((s) => s.ready && !s.dead).length;
  }

  addTurn(t: CoachTurn): void {
    if (this.disposed || this.finished) return;
    const plan = this.validPrefix(t.snapshot, t.plan);
    const turn: TurnWork = {
      id: this.nextTurnId++,
      round: t.round,
      snapshot: t.snapshot,
      plan,
      phase: this.noWorkers ? "done" : "cand",
      candDispatched: 0,
      candDone: 0,
      cands: [],
      plans: [],
      rows: [],
      n: 0,
      batchStart: 0,
      batchSize: 0,
      batchDispatched: 0,
      inflight: 0,
      missedWin: false,
      screenedDiff: 0,
      screenWin: null,
      finding: null,
    };
    this.turns.push(turn);
    if (this.noWorkers) {
      this.notify();
      this.maybeDone();
      return;
    }
    void this.ensureWorkers().then(() => this.pump());
    this.notify();
  }

  dropFrom(round: number): void {
    this.turns = this.turns.filter((t) => t.round < round);
    this.notify();
    this.pump();
  }

  setPaused(on: boolean): void {
    this.paused = on;
    if (!on) this.pump();
  }

  finish(): void {
    this.finished = true;
    if (this.report().done) {
      this.paused = false;
      this.maybeDone();
      return;
    }
    void this.ensureWorkers().then(() => {
      this.paused = false;
      this.pump();
      this.notify(true);
    });
    this.notify(true);
  }

  report(): CoachReport {
    const findings = this.turns
      .filter((t) => t.finding)
      .map((t) => t.finding as CoachFinding)
      .sort((a, b) => {
        if (a.kind !== b.kind) return a.kind === "missed-win" ? -1 : 1;
        const da = a.betterWin - a.playedWin;
        const db = b.betterWin - b.playedWin;
        if (db !== da) return db - da;
        return a.round - b.round;
      });
    const turns = this.turns.map((t) => ({ round: t.round, win: t.screenWin }));
    const checked = this.turns.filter((t) => t.phase === "done").length;
    const inflight = this.turns.reduce((n, t) => n + t.inflight, 0) + this.retryQueue.length;
    const done = this.finished && checked === this.turns.length && inflight === 0;
    return { findings, turns, checked, total: this.turns.length, done };
  }

  cancelGrade(): void {
    this.gradeGen += 1;
    this.abortRunningGrade();
    this.grading = false;
    if (!this.paused && !this.disposed) this.pump();
  }

  async grade(
    finding: CoachFinding,
    plan: Plan,
    onProgress?: (done: number, total: number) => void,
  ): Promise<CoachGrade> {
    if (this.disposed) throw new Error("coach disposed");
    this.gradeGen += 1;
    this.abortRunningGrade();
    const token = this.gradeGen;
    const trimmed = this.validPrefix(finding.snapshot, plan);
    if (planKey(trimmed) === planKey(finding.better)) {
      this.lastGradeRows = finding.betterSamples ?? [];
      this.grading = false;
      if (!this.paused && !this.disposed) this.pump();
      return this.gradeFromRows(finding, this.lastGradeRows, "better");
    }
    if (planKey(trimmed) === planKey(finding.played)) {
      this.lastGradeRows = finding.playedSamples ?? [];
      this.grading = false;
      if (!this.paused && !this.disposed) this.pump();
      return this.gradeFromRows(finding, this.lastGradeRows, "played");
    }

    const wereStopped = this.workersStopped;
    this.grading = true;
    try {
      await this.waitBusyIdle(token);
      this.throwIfGradeStale(token);
      if (this.workersStopped || this.workerCount === 0) {
        this.workersStopped = false;
        this.noWorkers = false;
        this.giveUpStarts = false;
        this.startFails = 0;
        await this.ensureWorkers();
        this.throwIfGradeStale(token);
      }
      if (this.workerCount === 0) throw new Error("no coach workers");
      const n = finding.samples > 0 ? finding.samples : this.limits.confirmSamples;
      if (n <= 0) {
        this.lastGradeRows = [];
        return this.gradeFromRows(finding, [], "new");
      }
      onProgress?.(0, n);
      const seed = stageSeed(finding.round, STAGE_CONFIRM);
      const rows = await this.sampleOnePlan(
        token,
        finding.snapshot,
        trimmed,
        seed,
        n,
        this.limits.horizonConfirm,
        true,
        onProgress,
      );
      this.throwIfGradeStale(token);
      this.lastGradeRows = rows;
      return this.gradeFromRows(finding, rows, "new");
    } finally {
      if (token === this.gradeGen) {
        this.grading = false;
        this.gradeRun = null;
        if (wereStopped || this.report().done) this.shutdownWorkers();
        else if (!this.paused && !this.disposed) this.pump();
      }
    }
  }

  dispose(): void {
    this.disposed = true;
    this.cancelGrade();
    if (this.notifyTimer) {
      clearTimeout(this.notifyTimer);
      this.notifyTimer = 0;
    }
    this.shutdownWorkers();
  }

  private throwIfGradeStale(token: number): void {
    if (this.disposed) throw new Error("coach disposed");
    if (token !== this.gradeGen) throw abortError();
  }

  private abortRunningGrade(): void {
    const run = this.gradeRun;
    if (run && !run.settled) {
      this.dropGradeRetries(run.id);
      this.settleGrade(run, abortError());
    }
    if (this.gradeRun === run) this.gradeRun = null;
  }

  private dropGradeRetries(turnId: number): void {
    this.retryQueue = this.retryQueue.filter((j) => j.turnId !== turnId);
  }

  private shutdownWorkers(): void {
    if (this.workersStopped && this.workers.length === 0) return;
    this.workersStopped = true;
    for (const s of this.workers) {
      try {
        s.w.terminate();
      } catch {
        /* already dead */
      }
    }
    this.workers = [];
    this.pending.clear();
    this.retryQueue = [];
  }

  private abandonWithoutWorkers(): void {
    this.noWorkers = true;
    this.giveUpStarts = true;
    for (const t of this.turns) {
      if (t.phase !== "done") this.markChecked(t);
    }
    this.notify(true);
    this.maybeDone();
  }

  private activeLimit(): number {
    if (this.grading) return this.poolSize;
    const half = Math.max(1, Math.floor(this.poolSize / 2));
    return this.finished ? this.poolSize : half;
  }

  private wantedCount(): number {
    return this.activeLimit();
  }

  private async ensureWorkers(): Promise<void> {
    if (this.disposed || this.workersStopped || this.noWorkers) return;
    if (this.starting) await this.starting;
    if (this.disposed || this.workersStopped || this.noWorkers) return;
    if (this.workerCount >= this.wantedCount() || this.giveUpStarts) return;
    const run = this.startLoop();
    this.starting = run;
    try {
      await run;
    } finally {
      if (this.starting === run) this.starting = null;
    }
  }

  private async startLoop(): Promise<void> {
    try {
      const mod = await this.compile();
      while (
        !this.disposed &&
        !this.workersStopped &&
        !this.giveUpStarts &&
        this.workerCount < this.wantedCount()
      ) {
        const ok = await this.spawn(mod);
        if (ok) {
          this.startFails = 0;
          continue;
        }
        this.startFails += 1;
        if (this.startFails >= 2) {
          this.giveUpStarts = true;
          if (this.workerCount === 0) this.abandonWithoutWorkers();
          break;
        }
      }
    } catch {
      this.abandonWithoutWorkers();
    }
  }

  private async compile(): Promise<WebAssembly.Module> {
    if (this.module) return this.module;
    const url = new URL("../pkg/kestrel_wasm_bg.wasm", import.meta.url);
    const resp = await fetch(url);
    try {
      this.module = await WebAssembly.compileStreaming(resp.clone());
    } catch {
      this.module = await WebAssembly.compile(await resp.arrayBuffer());
    }
    return this.module;
  }

  private spawn(mod: WebAssembly.Module): Promise<boolean> {
    return new Promise((resolve) => {
      let settled = false;
      const w = new CoachWorker();
      const slot: WorkerSlot = { w, ready: false, busy: false, dead: false };
      const finish = (ok: boolean) => {
        if (settled) return;
        settled = true;
        clearTimeout(t);
        if (!ok) {
          slot.dead = true;
          try {
            w.terminate();
          } catch {
            /* */
          }
          const idx = this.workers.indexOf(slot);
          if (idx >= 0) this.workers.splice(idx, 1);
        }
        resolve(ok);
      };
      const t = setTimeout(() => finish(false), 20_000);
      w.onerror = () => {
        if (!slot.ready) {
          finish(false);
          return;
        }
        this.onWorkerFail(slot);
      };
      w.addEventListener(
        "message",
        (ev: MessageEvent<{ type?: string; id?: number; ok?: boolean; json?: string; error?: string }>) => {
          const msg = ev.data;
          if (msg?.type === "ready") {
            slot.ready = true;
            finish(true);
            this.pump();
            return;
          }
          if (msg?.type === "error") {
            if (!slot.ready) {
              finish(false);
              return;
            }
            this.onWorkerFail(slot);
            return;
          }
          if (typeof msg?.id === "number") {
            this.onJobResult(slot, msg as { id: number; ok: boolean; json?: string; error?: string });
          }
        },
      );
      this.workers.push(slot);
      try {
        w.postMessage({ type: "init", module: mod, failInit: this.failInit });
      } catch {
        finish(false);
      }
    });
  }

  private onWorkerFail(slot: WorkerSlot): void {
    if (slot.dead) return;
    slot.dead = true;
    slot.busy = false;
    try {
      slot.w.terminate();
    } catch {
      /* */
    }
    const stuck = [...this.pending.values()].filter((j) => j.slot === slot);
    const idx = this.workers.indexOf(slot);
    if (idx >= 0) this.workers.splice(idx, 1);
    for (const job of stuck) {
      this.pending.delete(job.id);
      const turn = this.turns.find((x) => x.id === job.turnId);
      if (turn) turn.inflight = Math.max(0, turn.inflight - 1);
      this.failOrRetry(job);
    }
    if (this.workerCount === 0 && this.giveUpStarts) {
      this.abandonWithoutWorkers();
      return;
    }
    void this.ensureWorkers().then(() => this.pump());
  }

  private idle(): WorkerSlot | null {
    return this.workers.find((s) => s.ready && !s.busy && !s.dead) ?? null;
  }

  private busyCount(): number {
    return this.workers.filter((s) => s.busy).length;
  }

  private pump(): void {
    if (this.disposed || (this.workersStopped && !this.grading)) {
      this.maybeDone();
      return;
    }
    if (this.paused && !this.grading) {
      this.maybeDone();
      return;
    }
    const limit = this.activeLimit();
    while (this.busyCount() < limit) {
      const slot = this.idle();
      if (!slot) break;
      const job = this.takeRetry() ?? (this.grading ? this.nextGradeJob() : this.nextJob());
      if (!job) break;
      this.dispatch(slot, job);
    }
    this.maybeDone();
  }

  private nextJob(): Job | null {
    for (const t of this.turns) {
      if (t.phase !== "cand") continue;
      if (t.candDispatched >= this.limits.candidateRuns) continue;
      const run = t.candDispatched;
      t.candDispatched += 1;
      t.inflight += 1;
      return this.makeJob(t, {
        type: "candidates",
        snapshot: t.snapshot,
        p: this.seat,
        seed: stageSeed(t.round, STAGE_CAND, run),
        deckInfo: this.deckInfo,
      });
    }
    for (const t of this.turns) {
      if (t.phase !== "screen") continue;
      if (t.batchDispatched >= t.batchSize) {
        if (t.inflight > 0) continue;
        const remain = this.limits.screenMax - t.n;
        if (remain <= 0) continue;
        t.batchStart = t.n;
        t.batchSize = Math.min(this.limits.screenBatch, remain);
        t.batchDispatched = 0;
      }
      if (t.batchDispatched >= t.batchSize) continue;
      const count = Math.min(this.limits.chunk, t.batchSize - t.batchDispatched);
      const first = t.batchStart + t.batchDispatched;
      t.batchDispatched += count;
      t.inflight += 1;
      return this.makeJob(t, {
        type: "samples",
        snapshot: t.snapshot,
        p: this.seat,
        plansJson: JSON.stringify(t.plans),
        seed: stageSeed(t.round, STAGE_SCREEN),
        first,
        count,
        horizon: this.limits.horizonScreen,
        full: false,
        deckInfo: this.deckInfo,
      });
    }
    if (this.turns.some((t) => t.phase === "cand" || t.phase === "screen")) return null;
    const confirmable = this.turns
      .filter((t) => t.phase === "confirm")
      .sort((a, b) => {
        if (a.missedWin !== b.missedWin) return a.missedWin ? -1 : 1;
        if (b.screenedDiff !== a.screenedDiff) return b.screenedDiff - a.screenedDiff;
        return a.round - b.round;
      });
    for (const t of confirmable) {
      if (t.batchDispatched >= t.batchSize) {
        if (t.inflight > 0) continue;
        const remain = this.limits.confirmSamples - t.n;
        if (remain <= 0) continue;
        t.batchStart = t.n;
        t.batchSize = remain;
        t.batchDispatched = 0;
      }
      if (t.batchDispatched >= t.batchSize) continue;
      const count = Math.min(this.limits.chunk, t.batchSize - t.batchDispatched);
      const first = t.batchStart + t.batchDispatched;
      t.batchDispatched += count;
      t.inflight += 1;
      return this.makeJob(t, {
        type: "samples",
        snapshot: t.snapshot,
        p: this.seat,
        plansJson: JSON.stringify(t.plans),
        seed: stageSeed(t.round, STAGE_CONFIRM),
        first,
        count,
        horizon: this.limits.horizonConfirm,
        full: true,
        deckInfo: this.deckInfo,
      });
    }
    return null;
  }

  private makeJob(t: TurnWork, msg: Job["msg"]): Job {
    const fail = this.failLeft > 0;
    if (fail) this.failLeft -= 1;
    const job: Job = {
      id: this.nextJobId++,
      turnId: t.id,
      attempt: 0,
      fail,
      slot: null,
      msg,
    };
    this.pending.set(job.id, job);
    return job;
  }

  private dispatch(slot: WorkerSlot, job: Job): void {
    slot.busy = true;
    job.slot = slot;
    this.pending.set(job.id, job);
    this.chunksStarted += 1;
    try {
      slot.w.postMessage({ ...job.msg, id: job.id, fail: job.fail });
    } catch {
      slot.busy = false;
      this.pending.delete(job.id);
      const turn = this.turns.find((x) => x.id === job.turnId);
      if (turn) turn.inflight = Math.max(0, turn.inflight - 1);
      this.failOrRetry(job);
    }
  }

  private onJobResult(slot: WorkerSlot, msg: { id: number; ok: boolean; json?: string; error?: string }): void {
    slot.busy = false;
    const job = this.pending.get(msg.id);
    if (!job) {
      this.pump();
      return;
    }
    this.pending.delete(msg.id);
    const grade = this.gradeRun;
    if (grade && job.turnId === grade.id) {
      grade.inflight = Math.max(0, grade.inflight - 1);
      if (grade.settled) {
        this.pump();
        return;
      }
      if (!msg.ok) {
        if (job.msg.type === "samples" && this.trimGradeFromSampleError(grade, job, msg.error)) {
          this.pump();
          return;
        }
        this.failOrRetry(job);
        this.pump();
        return;
      }
      try {
        this.applyGradeSamples(grade, job, msg.json ?? "[]");
      } catch (e) {
        this.settleGrade(grade, e instanceof Error ? e : new Error(String(e)));
      }
      this.pump();
      return;
    }
    const turn = this.turns.find((t) => t.id === job.turnId);
    if (!turn) {
      this.pump();
      return;
    }
    turn.inflight = Math.max(0, turn.inflight - 1);
    if (!msg.ok) {
      if (job.msg.type === "samples" && this.trimActualFromSampleError(turn, job, msg.error)) {
        this.pump();
        return;
      }
      this.failOrRetry(job);
      this.pump();
      return;
    }
    try {
      if (job.msg.type === "candidates") this.applyCandidates(turn, msg.json ?? "[]");
      else this.applySamples(turn, job, msg.json ?? "[]");
    } catch {
      this.markChecked(turn);
    }
    this.notify();
    this.pump();
  }

  private failOrRetry(job: Job): void {
    const grade = this.gradeRun;
    if (grade && job.turnId === grade.id) {
      if (grade.settled) return;
      if (job.attempt < 1) {
        job.attempt += 1;
        job.slot = null;
        grade.inflight += 1;
        this.retryQueue.push(job);
        return;
      }
      this.settleGrade(grade, new Error("grade sample failed"));
      return;
    }
    const turn = this.turns.find((t) => t.id === job.turnId);
    if (!turn || turn.phase === "done") return;
    if (job.attempt < 1) {
      job.attempt += 1;
      job.slot = null;
      turn.inflight += 1;
      this.retryQueue.push(job);
      return;
    }
    this.markChecked(turn);
  }

  private applyCandidates(turn: TurnWork, json: string): void {
    turn.candDone += 1;
    const rows = JSON.parse(json) as Cand[];
    if (Array.isArray(rows)) {
      const by = new Map<string, Cand>();
      for (const c of turn.cands) by.set(planKey(c.plan), { plan: c.plan, mix: c.mix });
      for (const c of rows) {
        if (!c || typeof c.mix !== "number") continue;
        const k = planKey(c.plan);
        const prev = by.get(k);
        if (prev) prev.mix += c.mix;
        else by.set(k, { plan: c.plan, mix: c.mix });
      }
      turn.cands = [...by.values()];
    }
    if (turn.candDone < this.limits.candidateRuns) return;
    const played = planKey(turn.plan);
    const alts = turn.cands
      .filter((c) => planKey(c.plan) !== played)
      .sort((a, b) => b.mix - a.mix)
      .slice(0, this.limits.maxAlts)
      .map((c) => c.plan);
    if (alts.length === 0) {
      this.markChecked(turn);
      return;
    }
    turn.plans = [turn.plan, ...alts];
    turn.rows = turn.plans.map(() => []);
    turn.phase = "screen";
    turn.n = 0;
    turn.batchStart = 0;
    turn.batchSize = 0;
    turn.batchDispatched = 0;
  }

  private applySamples(turn: TurnWork, job: Job, json: string): void {
    if (job.msg.type !== "samples") return;
    const blocks = JSON.parse(json) as Sample[][];
    if (!Array.isArray(blocks)) return;
    const start = job.msg.first;
    for (let g = 0; g < blocks.length; g++) {
      const block = blocks[g] ?? [];
      for (let i = 0; i < turn.plans.length; i++) {
        const row = block[i];
        if (!row) continue;
        turn.rows[i]![start + g] = {
          v: Number(row.v),
          won: !!row.won,
          lost: !!row.lost,
          end: row.end == null ? null : Number(row.end),
        };
      }
    }
    if (turn.inflight > 0) return;
    if (turn.batchDispatched < turn.batchSize) return;
    turn.n = turn.batchStart + turn.batchSize;
    if (turn.phase === "screen") this.afterScreenBatch(turn);
    else if (turn.phase === "confirm") this.afterConfirm(turn);
  }

  private afterScreenBatch(turn: TurnWork): void {
    const n = turn.n;
    if (n <= 0) {
      this.markChecked(turn);
      return;
    }
    const actual = turn.rows[0]!;
    turn.screenWin = mean(sliceN(actual, n).map((s) => s.v));
    const keep: number[] = [];
    for (let i = 1; i < turn.plans.length; i++) {
      const rows = turn.rows[i]!;
      if (samplesEqual(rows, actual, n)) continue;
      let dup = false;
      for (const k of keep) {
        if (samplesEqual(rows, turn.rows[k]!, n)) {
          dup = true;
          break;
        }
      }
      if (dup) continue;
      const diffs = sliceN(rows, n).map((s, g) => s.v - actual[g]!.v);
      const d = mean(diffs);
      const s = se(diffs);
      const wonA = rate(actual, n, "won");
      const wonB = rate(rows, n, "won");
      const missedWin =
        wonB >= MISSED_WIN_SCREEN_BETTER && wonA < MISSED_WIN_SCREEN_PLAYED;
      if (!missedWin && d + SCREEN_SE_K * s < DROP_MARGIN) continue;
      keep.push(i);
    }
    if (keep.length === 0) {
      this.markChecked(turn);
      return;
    }
    turn.plans = [turn.plans[0]!, ...keep.map((i) => turn.plans[i]!)];
    turn.rows = [turn.rows[0]!, ...keep.map((i) => turn.rows[i]!)];
    turn.batchSize = 0;
    turn.batchDispatched = 0;
    if (turn.n < this.limits.screenMax) return;
    const wonA = rate(actual, n, "won");
    const missed: number[] = [];
    const misplay: { i: number; d: number }[] = [];
    for (let i = 1; i < turn.plans.length; i++) {
      const rows = turn.rows[i]!;
      const diffs = sliceN(rows, n).map((s, g) => s.v - actual[g]!.v);
      const d = mean(diffs);
      const s = se(diffs);
      const wonB = rate(rows, n, "won");
      if (wonB >= MISSED_WIN_SCREEN_BETTER && wonA < MISSED_WIN_SCREEN_PLAYED) missed.push(i);
      if (d >= SCREEN_DIFF && d >= SCREEN_SE_K * s) misplay.push({ i, d });
    }
    misplay.sort((a, b) => b.d - a.d);
    const shortIdx = new Set<number>(missed);
    for (const m of misplay.slice(0, this.limits.shortlistMax)) shortIdx.add(m.i);
    if (shortIdx.size === 0) {
      this.markChecked(turn);
      return;
    }
    const order = [...shortIdx].sort((a, b) => {
      const da = mean(sliceN(turn.rows[a]!, n).map((s, g) => s.v - actual[g]!.v));
      const db = mean(sliceN(turn.rows[b]!, n).map((s, g) => s.v - actual[g]!.v));
      return db - da;
    });
    turn.missedWin = missed.length > 0;
    turn.screenedDiff = Math.max(
      0,
      ...order.map((i) => mean(sliceN(turn.rows[i]!, n).map((s, g) => s.v - actual[g]!.v))),
    );
    turn.plans = [turn.plans[0]!, ...order.map((i) => turn.plans[i]!)];
    turn.rows = turn.plans.map(() => []);
    turn.n = 0;
    turn.batchStart = 0;
    turn.batchSize = 0;
    turn.batchDispatched = 0;
    turn.phase = "confirm";
  }

  private afterConfirm(turn: TurnWork): void {
    const n = turn.n;
    const actual = turn.rows[0]!;
    const wonA = rate(actual, n, "won");
    let bestMiss: { i: number; d: number; s: number } | null = null;
    let bestPlay: { i: number; d: number; s: number } | null = null;
    for (let i = 1; i < turn.plans.length; i++) {
      const rows = turn.rows[i]!;
      const diffs = sliceN(rows, n).map((s, g) => s.v - actual[g]!.v);
      const d = mean(diffs);
      const s = se(diffs);
      const wonB = rate(rows, n, "won");
      if (wonB >= MISSED_WIN_CONFIRM_BETTER && wonA < MISSED_WIN_CONFIRM_PLAYED) {
        if (!bestMiss || d > bestMiss.d) bestMiss = { i, d, s };
      }
      const endA = mean(sliceN(actual, n).map((x) => x.end ?? 0.5));
      const endB = mean(sliceN(rows, n).map((x) => x.end ?? 0.5));
      if (d >= CONFIRM_DIFF && d >= CONFIRM_SE_K * s && endB - endA >= CONFIRM_END) {
        if (!bestPlay || d > bestPlay.d) bestPlay = { i, d, s };
      }
    }
    const pick = bestMiss ?? bestPlay;
    if (!pick) {
      this.markChecked(turn);
      return;
    }
    const better = turn.rows[pick.i]!;
    const copyRows = (rows: Sample[]): CoachSample[] =>
      sliceN(rows, n).map((s) => ({ v: s.v, won: s.won, lost: s.lost, end: s.end ?? null }));
    turn.finding = {
      round: turn.round,
      kind: bestMiss ? "missed-win" : "misplay",
      played: turn.plan,
      better: turn.plans[pick.i]!,
      snapshot: turn.snapshot,
      playedWin: mean(sliceN(actual, n).map((x) => x.end ?? 0.5)),
      betterWin: mean(sliceN(better, n).map((x) => x.end ?? 0.5)),
      diff: pick.d,
      se: pick.s,
      samples: n,
      playedSamples: copyRows(actual),
      betterSamples: copyRows(better),
    };
    this.markChecked(turn);
  }

  private markChecked(t: TurnWork): void {
    t.phase = "done";
    t.inflight = 0;
    t.batchSize = 0;
    t.batchDispatched = 0;
  }

  private maybeDone(): void {
    if (this.grading) return;
    if (!this.report().done) return;
    this.notify(true);
    this.shutdownWorkers();
  }

  private trimActualFromSampleError(turn: TurnWork, job: Job, error?: string): boolean {
    const m = /invalid plan 0 at play (\d+)/.exec(error ?? "");
    if (!m || job.msg.type !== "samples") return false;
    const idx = Number(m[1]);
    const next = idx <= 0 ? [] : (turn.plan.slice(0, idx) as Plan);
    if (planKey(next) === planKey(turn.plan)) return false;
    turn.plan = next;
    if (turn.plans.length > 0) turn.plans[0] = next;
    job.msg.plansJson = JSON.stringify(turn.plans);
    job.attempt = 0;
    job.fail = false;
    job.slot = null;
    turn.inflight += 1;
    this.retryQueue.push(job);
    return true;
  }

  private validPrefix(snapshot: string, plan: Plan): Plan {
    if (!Array.isArray(plan) || plan.length === 0) return plan;
    try {
      const g = Game.fromSnapshot(snapshot);
      try {
        const idx = g.validate(this.seat, JSON.stringify(plan));
        if (idx < 0) return plan;
        if (idx === 0) return [];
        return plan.slice(0, idx) as Plan;
      } finally {
        g.free();
      }
    } catch {
      return plan;
    }
  }

  private takeRetry(): Job | null {
    if (!this.grading) return this.retryQueue.shift() ?? null;
    const id = this.gradeRun?.id;
    if (id == null) return null;
    const i = this.retryQueue.findIndex((j) => j.turnId === id);
    if (i < 0) return null;
    return this.retryQueue.splice(i, 1)[0] ?? null;
  }

  private waitBusyIdle(token: number): Promise<void> {
    return new Promise((resolve) => {
      const tick = (): void => {
        if (this.disposed || token !== this.gradeGen) {
          resolve();
          return;
        }
        if (this.busyCount() === 0 && !this.starting) {
          resolve();
          return;
        }
        setTimeout(tick, 15);
      };
      tick();
    });
  }

  private sampleOnePlan(
    token: number,
    snapshot: string,
    plan: Plan,
    seed: string,
    count: number,
    horizon: number,
    full: boolean,
    onProgress?: (done: number, total: number) => void,
  ): Promise<Sample[]> {
    return new Promise((resolve, reject) => {
      if (token !== this.gradeGen || this.disposed) {
        reject(this.disposed ? new Error("coach disposed") : abortError());
        return;
      }
      const run: GradeRun = {
        id: this.nextTurnId++,
        token,
        snapshot,
        plan,
        plans: [plan],
        rows: [[]],
        n: 0,
        batchStart: 0,
        batchSize: 0,
        batchDispatched: 0,
        inflight: 0,
        progressed: 0,
        seed,
        count,
        horizon,
        full,
        onProgress,
        resolve,
        reject,
        settled: false,
      };
      this.gradeRun = run;
      this.pump();
    });
  }

  private nextGradeJob(): Job | null {
    const g = this.gradeRun;
    if (!g || g.settled || g.token !== this.gradeGen) return null;
    if (g.batchDispatched >= g.batchSize) {
      if (g.inflight > 0) return null;
      const remain = g.count - g.n;
      if (remain <= 0) return null;
      g.batchStart = g.n;
      g.batchSize = remain;
      g.batchDispatched = 0;
    }
    if (g.batchDispatched >= g.batchSize) return null;
    const count = Math.min(this.limits.chunk, g.batchSize - g.batchDispatched);
    const first = g.batchStart + g.batchDispatched;
    g.batchDispatched += count;
    g.inflight += 1;
    const job: Job = {
      id: this.nextJobId++,
      turnId: g.id,
      attempt: 0,
      fail: false,
      slot: null,
      msg: {
        type: "samples",
        snapshot: g.snapshot,
        p: this.seat,
        plansJson: JSON.stringify(g.plans),
        seed: g.seed,
        first,
        count,
        horizon: g.horizon,
        full: g.full,
        deckInfo: this.deckInfo,
      },
    };
    this.pending.set(job.id, job);
    return job;
  }

  private applyGradeSamples(run: GradeRun, job: Job, json: string): void {
    if (run.settled) return;
    if (job.msg.type !== "samples") return;
    const blocks = JSON.parse(json) as Sample[][];
    if (!Array.isArray(blocks)) return;
    const start = job.msg.first;
    for (let g = 0; g < blocks.length; g++) {
      const block = blocks[g] ?? [];
      const row = block[0];
      if (!row) continue;
      run.rows[0]![start + g] = {
        v: Number(row.v),
        won: !!row.won,
        lost: !!row.lost,
        end: row.end == null ? null : Number(row.end),
      };
    }
    const got = filledCount(run.rows[0] ?? [], run.count);
    if (got > run.progressed) {
      run.progressed = got;
      run.onProgress?.(got, run.count);
    }
    if (run.inflight > 0) return;
    if (run.batchDispatched < run.batchSize) return;
    run.n = run.batchStart + run.batchSize;
    if (run.n >= run.count) this.settleGrade(run);
  }

  private trimGradeFromSampleError(run: GradeRun, job: Job, error?: string): boolean {
    const m = /invalid plan 0 at play (\d+)/.exec(error ?? "");
    if (!m || job.msg.type !== "samples") return false;
    const idx = Number(m[1]);
    const next = idx <= 0 ? [] : (run.plan.slice(0, idx) as Plan);
    if (planKey(next) === planKey(run.plan)) return false;
    run.plan = next;
    run.plans = [next];
    job.msg.plansJson = JSON.stringify(run.plans);
    job.attempt = 0;
    job.fail = false;
    job.slot = null;
    run.inflight += 1;
    this.retryQueue.push(job);
    return true;
  }

  private settleGrade(run: GradeRun, err?: Error): void {
    if (run.settled) return;
    run.settled = true;
    if (err) {
      run.reject(err);
      return;
    }
    run.resolve(run.rows[0] ?? []);
  }

  private gradeFromRows(finding: CoachFinding, newRows: Sample[], which: "new" | "played" | "better"): CoachGrade {
    const playedRows = finding.playedSamples ?? [];
    const betterRows = finding.betterSamples ?? [];
    let diffBetter: number;
    let seBetter: number;
    let diffPlayed: number;
    let sePlayed: number;
    if (which === "better") {
      diffBetter = 0;
      seBetter = 0;
      diffPlayed = finding.diff;
      sePlayed = finding.se;
    } else if (which === "played") {
      diffBetter = -finding.diff;
      seBetter = finding.se;
      diffPlayed = 0;
      sePlayed = 0;
    } else {
      const nPair = Math.min(newRows.length, playedRows.length, betterRows.length);
      if (nPair > 0) {
        const dB = newRows.slice(0, nPair).map((s, i) => s.v - betterRows[i]!.v);
        const dP = newRows.slice(0, nPair).map((s, i) => s.v - playedRows[i]!.v);
        diffBetter = mean(dB);
        seBetter = se(dB);
        diffPlayed = mean(dP);
        sePlayed = se(dP);
      } else {
        diffBetter = 0;
        seBetter = 0;
        diffPlayed = 0;
        sePlayed = 0;
      }
    }
    const win = newRows.length
      ? mean(newRows.map((s) => s.end ?? 0.5))
      : which === "better"
        ? finding.betterWin
        : finding.playedWin;
    const wonRate = newRows.length
      ? rate(newRows, newRows.length, "won")
      : which === "better" && finding.kind === "missed-win"
        ? 1
        : 0;
    return {
      verdict: gradeVerdict({
        kind: finding.kind,
        wonRate,
        diffBetter,
        seBetter,
        diffPlayed,
        sePlayed,
      }),
      win,
      playedWin: finding.playedWin,
      betterWin: finding.betterWin,
      diffBetter,
      seBetter,
      diffPlayed,
      sePlayed,
    };
  }

  private notify(force = false): void {
    if (this.disposed) return;
    const r = this.report();
    const fire = () => {
      this.lastNotify = Date.now();
      this.onUpdate?.(this.report());
    };
    if (r.done || force) {
      if (this.notifyTimer) {
        clearTimeout(this.notifyTimer);
        this.notifyTimer = 0;
      }
      fire();
      return;
    }
    const now = Date.now();
    const wait = UPDATE_MS - (now - this.lastNotify);
    if (wait <= 0) {
      fire();
      return;
    }
    if (!this.notifyTimer) {
      this.notifyTimer = setTimeout(() => {
        this.notifyTimer = 0;
        fire();
      }, wait) as unknown as number;
    }
  }
}

export async function coachReview(
  recordJson: string,
  seat: 0 | 1,
  deckInfo: "open" | "closed",
  workers?: number,
  limits?: CoachLimits,
): Promise<CoachReport> {
  const rec = JSON.parse(recordJson) as RecordJson;
  const coach = new Coach({ seat, deckInfo, workers, limits });
  try {
    const n = rec.rounds?.length ?? 0;
    for (let i = 0; i < n; i++) {
      const g = Game.fromRecord(recordJson, i);
      try {
        const snapshot = g.snapshot();
        const view = JSON.parse(g.view(-1)) as { round: number };
        const plan = (rec.rounds[i]?.[seat] ?? []) as Plan;
        coach.addTurn({ round: view.round, snapshot, plan });
      } finally {
        g.free();
      }
    }
    coach.finish();
    return await waitDone(coach);
  } finally {
    coach.dispose();
  }
}

function waitDone(coach: Coach): Promise<CoachReport> {
  return new Promise((resolve) => {
    const go = (r: CoachReport) => {
      if (r.done) {
        coach.onUpdate = null;
        resolve(r);
      }
    };
    coach.onUpdate = go;
    go(coach.report());
  });
}
