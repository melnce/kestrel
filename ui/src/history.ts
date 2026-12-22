import { Game } from "../pkg/kestrel_wasm.js";
import type { GameView, Plan, RecordJson, ResolveResult, StepView } from "./types.ts";

export const REVEAL_START_LABEL = "Reveal: all planned characters placed face-down";

function emptyFaceDown(): boolean[][][] {
  return [
    [
      [false, false, false],
      [false, false, false],
      [false, false, false],
    ],
    [
      [false, false, false],
      [false, false, false],
      [false, false, false],
    ],
  ];
}

/** Face-down marks for `Play::Unit` only — not space-targeting moves. */
export function faceDownFromUnitPlans(plans: [Plan, Plan]): boolean[][][] {
  const fd = emptyFaceDown();
  for (let p = 0; p < 2; p++) {
    for (const play of plans[p] ?? []) {
      if (play.play === "unit") {
        fd[p]![play.l]![play.s] = true;
      }
    }
  }
  return fd;
}

function plannedCardUids(plays: Plan): Set<number> {
  const uids = new Set<number>();
  for (const play of plays) {
    if (play.play === "unit" || play.play === "spell") uids.add(play.hand);
  }
  return uids;
}

function dropPlannedFromHand(
  hand: GameView["players"][0]["hand"],
  uids: Set<number>,
): GameView["players"][0]["hand"] {
  if (uids.size === 0) return hand;
  if (Array.isArray(hand)) {
    return hand.filter((c) => c.uid == null || !uids.has(c.uid));
  }
  return { count: Math.max(0, hand.count - uids.size) };
}

/** Prepend the synthetic reveal-start step (round-start board + plan backs). */
export function withRevealStart(
  startView: GameView,
  plans: [Plan, Plan],
  result: ResolveResult,
): ResolveResult {
  const view = JSON.parse(JSON.stringify(startView)) as GameView;
  const accepted: [Plan, Plan] = [
    plans[0]!.slice(0, result.accepted[0]),
    plans[1]!.slice(0, result.accepted[1]),
  ];
  view.faceDown = faceDownFromUnitPlans(accepted);
  for (let p = 0; p < 2; p++) {
    const uids = plannedCardUids(accepted[p]!);
    if (uids.size === 0) continue;
    view.players[p]!.hand = dropPlannedFromHand(view.players[p]!.hand, uids);
  }
  return {
    accepted: result.accepted,
    steps: [{ label: REVEAL_START_LABEL, view }, ...result.steps],
  };
}

/** One fully resolved round, kept in the session for cross-round playback. */
export type HistoryRound = {
  round: number;
  start: string;
  plans: [Plan, Plan];
  accepted: [number, number];
  steps: StepView[];
};

export type HistoryCursor = {
  roundIndex: number;
  stepIndex: number;
};

export function lastRoundCursor(history: HistoryRound[]): HistoryCursor | null {
  if (!history.length) return null;
  return { roundIndex: history.length - 1, stepIndex: 0 };
}

export function lastRoundCursorAtEnd(history: HistoryRound[]): HistoryCursor | null {
  if (!history.length) return null;
  const roundIndex = history.length - 1;
  const steps = history[roundIndex]!.steps;
  return { roundIndex, stepIndex: Math.max(0, steps.length - 1) };
}

export function atHistoryStart(_history: HistoryRound[], c: HistoryCursor): boolean {
  return c.roundIndex <= 0 && c.stepIndex <= 0;
}

export function atHistoryEnd(history: HistoryRound[], c: HistoryCursor): boolean {
  if (!history.length) return true;
  const last = history.length - 1;
  const steps = history[last]!.steps;
  return c.roundIndex >= last && c.stepIndex >= Math.max(0, steps.length - 1);
}

export function historyPrev(history: HistoryRound[], c: HistoryCursor): HistoryCursor {
  if (c.stepIndex > 0) return { roundIndex: c.roundIndex, stepIndex: c.stepIndex - 1 };
  if (c.roundIndex > 0) {
    const prev = history[c.roundIndex - 1]!;
    return { roundIndex: c.roundIndex - 1, stepIndex: Math.max(0, prev.steps.length - 1) };
  }
  return c;
}

export function historyNext(history: HistoryRound[], c: HistoryCursor): HistoryCursor {
  const round = history[c.roundIndex];
  if (!round) return c;
  if (c.stepIndex + 1 < round.steps.length) {
    return { roundIndex: c.roundIndex, stepIndex: c.stepIndex + 1 };
  }
  if (c.roundIndex + 1 < history.length) return { roundIndex: c.roundIndex + 1, stepIndex: 0 };
  return c;
}

export function historyJumpRound(history: HistoryRound[], roundIndex: number): HistoryCursor {
  if (!history.length) return { roundIndex: 0, stepIndex: 0 };
  const i = Math.max(0, Math.min(roundIndex, history.length - 1));
  return { roundIndex: i, stepIndex: 0 };
}

export function historyJumpStep(
  history: HistoryRound[],
  roundIndex: number,
  stepIndex: number,
): HistoryCursor {
  const round = history[roundIndex];
  if (!round) return { roundIndex: 0, stepIndex: 0 };
  const i = Math.max(0, Math.min(stepIndex, Math.max(0, round.steps.length - 1)));
  return { roundIndex, stepIndex: i };
}

export function popLastRound(history: HistoryRound[]): HistoryRound[] {
  return history.slice(0, Math.max(0, history.length - 1));
}

export function fillRoundSelect(sel: HTMLSelectElement, history: HistoryRound[], selected: number): void {
  sel.innerHTML = history.map((h, i) => `<option value="${i}">Round ${h.round}</option>`).join("");
  sel.value = String(selected);
}

export function currentHistoryStep(history: HistoryRound[], c: HistoryCursor): StepView | undefined {
  return history[c.roundIndex]?.steps[c.stepIndex];
}

export function previousHistoryStep(history: HistoryRound[], c: HistoryCursor): StepView | undefined {
  if (c.stepIndex > 0) return history[c.roundIndex]?.steps[c.stepIndex - 1];
  if (c.roundIndex > 0) {
    const prev = history[c.roundIndex - 1]!;
    return prev.steps[prev.steps.length - 1];
  }
  return undefined;
}

/** Re-resolve each committed round from the record. `resolve` is deterministic. */
export function rebuildHistoryFromRecord(rec: RecordJson): HistoryRound[] {
  const out: HistoryRound[] = [];
  const json = JSON.stringify(rec);
  for (let i = 0; i < rec.rounds.length; i++) {
    const g = Game.fromRecord(json, i);
    try {
      const start = g.snapshot();
      const view = JSON.parse(g.view(-1)) as GameView;
      const [a, b] = rec.rounds[i]!;
      const resolved = JSON.parse(g.resolve(JSON.stringify(a), JSON.stringify(b))) as ResolveResult;
      const result = withRevealStart(view, [a, b], resolved);
      out.push({
        round: view.round || i + 1,
        start,
        plans: [a, b],
        accepted: result.accepted,
        steps: result.steps,
      });
    } finally {
      g.free();
    }
  }
  return out;
}
