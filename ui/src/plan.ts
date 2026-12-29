import { laneName, placeName } from "./places.ts";
import type { Play, Plan, Target } from "./types.ts";
import { playHandUid } from "./types.ts";

export type PickState = {
  hand: number | null;
  move: number | null;
  space: { l: number; s: number } | null;
  targets: Target[];
  choices: number[];
};

export const emptyPick = (): PickState => ({
  hand: null,
  move: null,
  space: null,
  targets: [],
  choices: [],
});

export type Highlight =
  | { kind: "space"; p: number; l: number; s: number; reason: string }
  | { kind: "barrier"; p: number; l: number; reason: string };

export type NextPick =
  | { t: "idle" }
  | { t: "spaces"; options: { l: number; s: number }[]; actor: "unit" | "move" }
  | { t: "target"; options: Target[] }
  | { t: "choice"; options: number[] }
  | { t: "commit"; play: Play };

function sameTarget(a: Target, b: Target): boolean {
  if (a.t !== b.t) return false;
  if (a.t === "char" && b.t === "char") return a.p === b.p && a.l === b.l && a.s === b.s;
  if (a.t === "barrier" && b.t === "barrier") return a.p === b.p && a.l === b.l;
  if (a.t === "space" && b.t === "space") return a.l === b.l && a.s === b.s;
  return false;
}

function samePlay(a: Play, b: Play): boolean {
  return JSON.stringify(a) === JSON.stringify(b);
}

export function filterLegal(legal: Play[], pick: PickState): Play[] {
  return legal.filter((p) => {
    if (pick.hand != null && playHandUid(p) !== pick.hand) return false;
    if (pick.move != null) {
      if (p.play !== "move" || p.unit !== pick.move) return false;
    }
    if (pick.hand != null && p.play === "move") return false;
    if (pick.space) {
      if (p.play === "unit" || p.play === "move") {
        if (p.l !== pick.space.l || p.s !== pick.space.s) return false;
      }
    }
    if (p.play === "unit" || p.play === "spell") {
      for (let i = 0; i < pick.targets.length; i++) {
        const t = p.targets[i];
        if (!t || !sameTarget(t, pick.targets[i]!)) return false;
      }
      for (let i = 0; i < pick.choices.length; i++) {
        if (p.choices[i] !== pick.choices[i]) return false;
      }
    }
    return true;
  });
}

export function nextPick(legal: Play[], pick: PickState, actor: number): NextPick {
  if (pick.hand == null && pick.move == null) return { t: "idle" };
  const rem = filterLegal(legal, pick);
  if (rem.length === 0) return { t: "idle" };
  if (rem.length === 1) {
    const p = rem[0]!;
    const needSpace = (p.play === "unit" || p.play === "move") && pick.space == null;
    const needTargets = (p.play === "unit" || p.play === "spell") && pick.targets.length < p.targets.length;
    const needChoices = (p.play === "unit" || p.play === "spell") && pick.choices.length < p.choices.length;
    if (!needSpace && !needTargets && !needChoices) return { t: "commit", play: p };
  }
  if (rem.every((p) => rem[0] && samePlay(p, rem[0]))) {
    return { t: "commit", play: rem[0]! };
  }

  const unitsOrMoves = rem.filter((p) => p.play === "unit" || p.play === "move");
  if (unitsOrMoves.length && pick.space == null) {
    const opts: { l: number; s: number }[] = [];
    for (const p of unitsOrMoves) {
      if (p.play === "unit" || p.play === "move") {
        if (!opts.some((o) => o.l === p.l && o.s === p.s)) opts.push({ l: p.l, s: p.s });
      }
    }
    if (opts.length) return { t: "spaces", options: opts, actor: rem[0]?.play === "move" ? "move" : "unit" };
  }

  const withT = rem.filter((p) => p.play === "unit" || p.play === "spell") as Extract<Play, { targets: Target[] }>[];
  if (withT.length) {
    const i = pick.targets.length;
    const options: Target[] = [];
    let any = false;
    for (const p of withT) {
      if (i < p.targets.length) {
        any = true;
        const t = p.targets[i]!;
        if (!options.some((o) => sameTarget(o, t))) options.push(t);
      }
    }
    if (any && options.length) return { t: "target", options };
    const ci = pick.choices.length;
    const choices: number[] = [];
    let anyC = false;
    for (const p of withT) {
      if (ci < p.choices.length) {
        anyC = true;
        const c = p.choices[ci]!;
        if (!choices.includes(c)) choices.push(c);
      }
    }
    if (anyC && choices.length) return { t: "choice", options: choices };
  }
  void actor;
  if (rem.length === 1) return { t: "commit", play: rem[0]! };
  return { t: "idle" };
}

export function highlights(next: NextPick, actor: number): Highlight[] {
  if (next.t === "spaces") {
    return next.options.map((o) => ({
      kind: "space" as const,
      p: actor,
      l: o.l,
      s: o.s,
      reason: next.actor === "move" ? "Legal move destination" : "Legal play space",
    }));
  }
  if (next.t === "target") {
    const out: Highlight[] = [];
    for (const t of next.options) {
      if (t.t === "char") {
        out.push({ kind: "space", p: t.p, l: t.l, s: t.s, reason: "Legal target" });
      } else if (t.t === "barrier") {
        out.push({ kind: "barrier", p: t.p, l: t.l, reason: "Legal barrier target" });
      } else {
        out.push({ kind: "space", p: actor, l: t.l, s: t.s, reason: "Legal destination" });
      }
    }
    return out;
  }
  return [];
}

export type DescribePlayOpts = {
  /** Earlier plays in this plan, used to name own units not yet on the board. */
  prior?: Play[];
  /** Acting player, so barrier sides are "your" / "enemy". */
  acting?: number;
  /**
   * Visible character name at a space, or null when hidden / empty.
   * Must not leak face-down or opponent-hidden identity.
   */
  nameChar?: (p: number, l: number, s: number) => string | null;
};

function describeBarrier(p: number, l: number, acting?: number): string {
  const side =
    acting == null ? (p === 0 ? "A" : "B") : p === acting ? "your" : "enemy";
  return `${side} barrier at ${laneName(l)}`;
}

export function describeTarget(t: Target, nameOf: (uid: number) => string, opts?: DescribePlayOpts): string {
  if (t.t === "barrier") return describeBarrier(t.p, t.l, opts?.acting);
  if (t.t === "space") return placeName(t.l, t.s);
  const seen = opts?.nameChar?.(t.p, t.l, t.s);
  if (seen) return seen;
  if (opts?.prior) {
    for (const play of opts.prior) {
      if (play.play === "unit" && play.l === t.l && play.s === t.s && (opts.acting == null || t.p === opts.acting)) {
        return nameOf(play.hand);
      }
    }
  }
  return placeName(t.l, t.s);
}

export function describePlay(p: Play, nameOf: (uid: number) => string, opts?: DescribePlayOpts): string {
  let base: string;
  if (p.play === "unit") base = `Play ${nameOf(p.hand)} at ${placeName(p.l, p.s)}`;
  else if (p.play === "spell") base = `Cast ${nameOf(p.hand)}`;
  else return `Move ${nameOf(p.unit)} to ${placeName(p.l, p.s)}`;
  const targets = p.targets;
  if (!targets.length) return base;
  const names = targets.map((t) => describeTarget(t, nameOf, opts));
  return `${base} → ${names.join(", ")}`;
}

export function ghostSpaces(plan: Plan): { l: number; s: number; hand: number }[] {
  return plan.filter((p): p is Extract<Play, { play: "unit" }> => p.play === "unit").map((p) => ({ l: p.l, s: p.s, hand: p.hand }));
}
