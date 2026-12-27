/** Visual playback only. No plan/legal/bot logic. */

import { artImgHtml } from "./art.ts";
import { esc, unitHealthValue } from "./render.ts";
import type { GameView, UnitView } from "./types.ts";

export const ANIM_STORAGE_KEY = "kestrel.animations";

export const FLIP_MS = 350;
export const SUMMON_MS = 280;
export const LUNGE_MS = 340;
/** When the lunge touches its target: flash, shake, number and sound start here. */
export const IMPACT_MS = 140;
export const POP_MS = 700;
const FLASH_MS = 260;
const SHARD_MS = 560;
export const SHAKE_MS = 280;
export const DEATH_MS = 320;
export const BAR_MS = 280;

const running = new Set<Animation>();
const fxNodes = new Set<HTMLElement>();

export function prefersReducedMotion(): boolean {
  return window.matchMedia("(prefers-reduced-motion: reduce)").matches;
}

export function animationsPref(): boolean {
  try {
    const v = localStorage.getItem(ANIM_STORAGE_KEY);
    if (v == null) return true;
    return v !== "0" && v !== "false";
  } catch {
    return true;
  }
}

/** Toggle on, and the OS is not asking for reduced motion. */
export function animationsEnabled(): boolean {
  return animationsPref() && !prefersReducedMotion();
}

export function setAnimationsEnabled(on: boolean): void {
  try {
    localStorage.setItem(ANIM_STORAGE_KEY, on ? "1" : "0");
  } catch {
    /* quota / private mode */
  }
}

function track(anim: Animation, onDone?: () => void): Animation {
  running.add(anim);
  const done = (): void => {
    running.delete(anim);
    onDone?.();
  };
  anim.finished.then(done, done);
  return anim;
}

function clearFxNode(el: HTMLElement): void {
  el.remove();
  fxNodes.delete(el);
}

export function cancelBoardAnimations(board?: HTMLElement | null, fxLayer?: HTMLElement | null): void {
  for (const a of [...running]) {
    try {
      a.cancel();
    } catch {
      /* already finished */
    }
  }
  running.clear();
  for (const n of [...fxNodes]) n.remove();
  fxNodes.clear();
  fxLayer?.replaceChildren();
  if (board) {
    for (const a of board.getAnimations({ subtree: true })) {
      try {
        a.cancel();
      } catch {
        /* */
      }
    }
  }
}

export type CombatLunge = {
  l: number;
  s: number;
  attackers: (0 | 1)[];
  target:
    | { kind: "unit"; p: 0 | 1 }
    | { kind: "barrier"; p: 0 | 1; l: number }
    | null;
};

function ownerFromLetter(ch: string): 0 | 1 | null {
  if (ch === "A") return 0;
  if (ch === "B") return 1;
  return null;
}

/**
 * Parse a combat step label. Skip (return null) when the attacker cannot be
 * identified — never guess the wrong card.
 */
export function parseCombatLunge(label: string): CombatLunge | null {
  const head = /^combat L(\d) S(\d)(?: \(Double Attack\))?(?:: (.*))?$/.exec(label);
  if (!head) return null;
  const l = Number(head[1]);
  const s = Number(head[2]);
  const rest = head[3];
  if (rest == null || rest === "") return null;
  if (l < 0 || l > 2 || s < 0 || s > 2) return null;

  const attackers = new Set<0 | 1>();
  let target: CombatLunge["target"] = null;

  const attackOnly = / attack$/.test(rest) && !rest.includes(" hits ") && !rest.includes(" destroys ");
  if (attackOnly) {
    for (const m of rest.matchAll(/\(([AB])\)/g)) {
      const p = ownerFromLetter(m[1]!);
      if (p != null) attackers.add(p);
    }
    return attackers.size ? { l, s, attackers: [...attackers], target: null } : null;
  }

  for (const part of rest.split("; ")) {
    const hitUnit = /^(.+) \(([AB])\) hits (.+) \(([AB])\) for (\d+)$/.exec(part);
    const hitBar = /^(.+) \(([AB])\) hits ([AB])'s barrier for (\d+)$/.exec(part);
    const hitBarL = /^(.+) \(([AB])\) hits ([AB])'s L(\d) barrier for (\d+)$/.exec(part);
    const dest = /^(.+) \(([AB])\) destroys (.+) \(([AB])\)$/.exec(part);
    if (hitUnit) {
      const ap = ownerFromLetter(hitUnit[2]!);
      const tp = ownerFromLetter(hitUnit[4]!);
      if (ap == null || tp == null) continue;
      attackers.add(ap);
      if (!target) target = { kind: "unit", p: tp };
    } else if (hitBar) {
      const ap = ownerFromLetter(hitBar[2]!);
      const tp = ownerFromLetter(hitBar[3]!);
      if (ap == null || tp == null) continue;
      attackers.add(ap);
      if (!target) target = { kind: "barrier", p: tp, l };
    } else if (hitBarL) {
      const ap = ownerFromLetter(hitBarL[2]!);
      const tp = ownerFromLetter(hitBarL[3]!);
      const tl = Number(hitBarL[4]);
      if (ap == null || tp == null || tl < 0 || tl > 2) continue;
      attackers.add(ap);
      if (!target) target = { kind: "barrier", p: tp, l: tl };
    } else if (dest) {
      const ap = ownerFromLetter(dest[2]!);
      const tp = ownerFromLetter(dest[4]!);
      if (ap == null || tp == null) continue;
      attackers.add(ap);
      if (!target) target = { kind: "unit", p: tp };
    }
  }

  if (!attackers.size) return null;
  return { l, s, attackers: [...attackers], target };
}

function spaceEl(board: HTMLElement, p: number, l: number, s: number): HTMLElement | null {
  return board.querySelector(`[data-act="space"][data-p="${p}"][data-l="${l}"][data-s="${s}"]`);
}

function barrierEl(board: HTMLElement, p: number, l: number): HTMLElement | null {
  return board.querySelector(`[data-act="barrier"][data-p="${p}"][data-l="${l}"]`);
}

function fdAt(view: GameView, p: number, l: number, s: number): boolean {
  return Boolean(view.faceDown?.[p]?.[l]?.[s]);
}

function uidPos(view: GameView, uid: number): { p: number; l: number; s: number } | null {
  for (let p = 0; p < 2; p++) {
    for (let l = 0; l < 3; l++) {
      for (let s = 0; s < 3; s++) {
        if (view.board[p]![l]![s]?.uid === uid) return { p, l, s };
      }
    }
  }
  return null;
}

function overlayAt(layer: HTMLElement, anchor: Element, className: string): HTMLElement {
  const el = document.createElement("div");
  el.className = className;
  el.setAttribute("aria-hidden", "true");
  const lr = layer.getBoundingClientRect();
  const ar = anchor.getBoundingClientRect();
  el.style.left = `${ar.left - lr.left}px`;
  el.style.top = `${ar.top - lr.top}px`;
  el.style.width = `${ar.width}px`;
  el.style.height = `${ar.height}px`;
  layer.appendChild(el);
  fxNodes.add(el);
  return el;
}

function popAt(layer: HTMLElement, anchor: Element, delta: number, delay: number): void {
  if (delta === 0) return;
  const el = document.createElement("div");
  el.className = `anim-fx anim-pop ${delta < 0 ? "anim-pop-dmg" : "anim-pop-heal"}`;
  el.setAttribute("aria-hidden", "true");
  el.textContent = delta < 0 ? `${delta}` : `+${delta}`;
  const lr = layer.getBoundingClientRect();
  const ar = anchor.getBoundingClientRect();
  el.style.left = `${ar.left + ar.width / 2 - lr.left}px`;
  el.style.top = `${ar.top + ar.height * 0.3 - lr.top}px`;
  layer.appendChild(el);
  fxNodes.add(el);
  const big = 1.15 + 0.35 * force(delta);
  const anim = el.animate(
    [
      { transform: "translate(-50%, -50%) scale(0.6)", opacity: 0, offset: 0 },
      { transform: `translate(-50%, -50%) scale(${big})`, opacity: 1, offset: 0.12 },
      { transform: "translate(-50%, -50%) scale(1)", opacity: 1, offset: 0.3 },
      { transform: "translate(-50%, -80%) scale(1)", opacity: 1, offset: 0.65 },
      { transform: "translate(-50%, -130%) scale(1)", opacity: 0, offset: 1 },
    ],
    { duration: POP_MS, delay, fill: "backwards", easing: "ease-out" },
  );
  track(anim, () => clearFxNode(el));
}

/** 0 to 1: 1 damage barely moves a card, 8 and more is a full blow. */
function force(delta: number): number {
  return Math.min(1, Math.abs(delta) / 8);
}

function shake(el: HTMLElement, delta: number, delay: number): void {
  const d = 3 + 6 * force(delta);
  track(
    el.animate(
      [
        { transform: "translateX(0)" },
        { transform: `translateX(${-d}px)` },
        { transform: `translateX(${d * 0.8}px)` },
        { transform: `translateX(${-d * 0.45}px)` },
        { transform: "translateX(0)" },
      ],
      { duration: SHAKE_MS, delay, easing: "ease-in-out", composite: "add" },
    ),
  );
}

/** The struck card itself lights up, so the flash follows it when it is lunging too. */
function flash(el: HTMLElement, delta: number, delay: number): void {
  const peak = 1.8 + 1.2 * force(delta);
  track(
    el.animate([{ filter: `brightness(${peak}) saturate(0.7)` }, { filter: "brightness(1) saturate(1)" }], {
      duration: FLASH_MS,
      delay,
      easing: "ease-out",
    }),
  );
}

/** A barrier that falls bursts into pieces. */
function playBreak(layer: HTMLElement, bar: Element, delay: number): void {
  const lr = layer.getBoundingClientRect();
  const br = bar.getBoundingClientRect();
  const count = 16;
  const inward = br.top + br.height / 2 < lr.top + lr.height / 2 ? 1 : -1;
  for (let i = 0; i < count; i++) {
    const el = document.createElement("div");
    el.className = "anim-fx anim-shard";
    el.setAttribute("aria-hidden", "true");
    const across = (i + 0.5) / count;
    el.style.left = `${br.left - lr.left + br.width * across}px`;
    el.style.top = `${br.top - lr.top + br.height / 2}px`;
    layer.appendChild(el);
    fxNodes.add(el);
    // Fixed spread, always towards the middle of the board: the layer clips at its edges.
    const dx = (across - 0.5) * 130;
    const dy = inward * (30 + ((i * 37) % 90));
    const turn = (i % 2 ? 1 : -1) * (140 + ((i * 53) % 160));
    track(
      el.animate(
        [
          { transform: "translate(-50%, -50%) rotate(0deg) scale(1)", opacity: 1, easing: "ease-out" },
          { transform: `translate(calc(-50% + ${dx}px), calc(-50% + ${dy}px)) rotate(${turn}deg) scale(0.55)`, opacity: 0 },
        ],
        { duration: SHARD_MS, delay },
      ),
      () => clearFxNode(el),
    );
  }
}

function playFlip(unit: HTMLElement, layer: HTMLElement): void {
  const back = overlayAt(layer, unit, "anim-fx anim-flip-back");
  track(
    back.animate(
      [
        { transform: "rotateY(0deg)", opacity: 1, offset: 0 },
        { transform: "rotateY(90deg)", opacity: 1, offset: 0.5 },
        { transform: "rotateY(90deg)", opacity: 0, offset: 1 },
      ],
      { duration: FLIP_MS, easing: "ease-in-out" },
    ),
    () => clearFxNode(back),
  );
  track(
    unit.animate(
      [
        { transform: "rotateY(-90deg)", opacity: 0, offset: 0 },
        { transform: "rotateY(-90deg)", opacity: 0, offset: 0.5 },
        { transform: "rotateY(0deg)", opacity: 1, offset: 1 },
      ],
      { duration: FLIP_MS, easing: "ease-in-out" },
    ),
  );
}

function playSummon(unit: HTMLElement): void {
  track(
    unit.animate(
      [
        { transform: "scale(0.82)", opacity: 0 },
        { transform: "scale(1)", opacity: 1 },
      ],
      { duration: SUMMON_MS, easing: "cubic-bezier(0.22, 0.9, 0.28, 1)" },
    ),
  );
}

function playDeath(layer: HTMLElement, anchor: Element, u: UnitView, delay: number): HTMLElement {
  const ownerClass = u.owner === 0 ? "owner-a" : "owner-b";
  const side = u.owner === 0 ? "A" : "B";
  const art = artImgHtml(u.id);
  const ghost = overlayAt(layer, anchor, `anim-fx anim-death ${ownerClass} ${art ? "has-art" : ""}`);
  ghost.innerHTML = `${art}<span class="owner-tag">${side}</span><span class="card-name">${esc(u.name)}</span>`;
  const img = ghost.querySelector("img");
  if (img) {
    // Already on the board a moment ago: show it at once, not a frame late.
    img.loading = "eager";
    img.decoding = "sync";
  }
  track(
    ghost.animate(
      [
        { transform: "scale(1) rotate(0deg)", opacity: 1 },
        { transform: "scale(0.66) rotate(-5deg)", opacity: 0 },
      ],
      { duration: DEATH_MS, delay, fill: "backwards", easing: "ease-in" },
    ),
    () => clearFxNode(ghost),
  );
  return ghost;
}

/** How far the attacker moves: most of the way to its target, never on top of it. */
function lungeVector(from: HTMLElement, to: Element | null, fallbackDy: number): { dx: number; dy: number } {
  if (!to) return { dx: 0, dy: fallbackDy };
  const a = from.getBoundingClientRect();
  const b = to.getBoundingClientRect();
  const dx = b.left + b.width / 2 - (a.left + a.width / 2);
  const dy = b.top + b.height / 2 - (a.top + a.height / 2);
  const dist = Math.hypot(dx, dy);
  if (dist < 1) return { dx: 0, dy: fallbackDy };
  const reach = Math.min(dist * 0.4, a.height * 0.4);
  return { dx: (dx / dist) * reach, dy: (dy / dist) * reach };
}

function playLunge(board: HTMLElement, bottom: 0 | 1, info: CombatLunge, ghosts: Map<Element, HTMLElement>): void {
  const top = (1 - bottom) as 0 | 1;
  for (const p of info.attackers) {
    const cell = spaceEl(board, p, info.l, info.s);
    const el = cell && (ghosts.get(cell) ?? (cell.classList.contains("unit") ? cell : null));
    if (!el) continue;
    const t = info.target;
    const down = t?.kind === "barrier" ? t.p !== top : p !== bottom;
    // The label names the first target only, so a second attacker aims back at the first.
    let target: Element | null = null;
    if (t?.kind === "barrier" && t.p !== p) target = barrierEl(board, t.p, t.l);
    else if (t?.kind === "unit") target = spaceEl(board, 1 - p, info.l, info.s);
    const { dx, dy } = lungeVector(el, target, down ? 20 : -20);
    track(
      el.animate(
        [
          { transform: "translate(0, 0)", easing: "cubic-bezier(0.6, 0, 0.9, 0.5)" },
          {
            transform: `translate(${-dx * 0.14}px, ${-dy * 0.14}px)`,
            offset: 0.16,
            easing: "cubic-bezier(0.5, 0, 1, 0.8)",
          },
          { transform: `translate(${dx}px, ${dy}px)`, offset: IMPACT_MS / LUNGE_MS, easing: "ease-out" },
          { transform: "translate(0, 0)" },
        ],
        { duration: LUNGE_MS, composite: "add" },
      ),
    );
    track(el.animate([{ zIndex: 4 }, { zIndex: 4 }], { duration: LUNGE_MS }));
  }
}

function playBar(fill: HTMLElement, fromPct: number, toPct: number, delay: number): void {
  const from = `${Math.max(0, Math.min(100, fromPct))}%`;
  const to = `${Math.max(0, Math.min(100, toPct))}%`;
  track(fill.animate([{ width: from }, { width: to }], { duration: BAR_MS, delay, fill: "backwards", easing: "ease-out" }));
}

function barrierPct(b: { hp: number; max: number }): number {
  return b.max > 0 ? (100 * b.hp) / b.max : 0;
}

export type PlayAnimOpts = {
  board: HTMLElement;
  fxLayer: HTMLElement;
  events: BoardEvent[];
  label?: string;
  bottom: 0 | 1;
};

type At = { p: number; l: number; s: number };

export type BoardEvent =
  | (At & { kind: "flip" })
  | (At & { kind: "summon" })
  | (At & { kind: "death"; unit: UnitView; lost: number })
  | (At & { kind: "health"; delta: number })
  | { kind: "barrier"; p: number; l: number; delta: number; fromPct: number; toPct: number; broken: boolean };

/** What changed on the board between two steps. Drives both animations and sounds. */
export function boardEvents(prev: GameView, cur: GameView): BoardEvent[] {
  const out: BoardEvent[] = [];
  for (let p = 0; p < 2; p++) {
    for (let l = 0; l < 3; l++) {
      const pb = prev.players[p]!.barriers[l]!;
      const cb = cur.players[p]!.barriers[l]!;
      if (cb.hp !== pb.hp || pb.max !== cb.max) {
        out.push({
          kind: "barrier",
          p,
          l,
          delta: cb.hp - pb.hp,
          fromPct: barrierPct(pb),
          toPct: barrierPct(cb),
          broken: pb.hp > 0 && cb.hp <= 0,
        });
      }
      for (let s = 0; s < 3; s++) {
        const pu = prev.board[p]![l]![s];
        const cu = cur.board[p]![l]![s];
        const pFd = fdAt(prev, p, l, s);
        const cFd = fdAt(cur, p, l, s);
        const at = { p, l, s };

        if (pFd && cu && !cFd) out.push({ kind: "flip", ...at });
        else if (!pFd && cu && !cFd && cu.uid !== pu?.uid && !uidPos(prev, cu.uid)) {
          out.push({ kind: "summon", ...at });
        }

        if (pu && pu.uid !== cu?.uid && !(cFd && !cu) && !uidPos(cur, pu.uid)) {
          // Replaced on the spot: the old card fades, but nothing hit it.
          out.push({ kind: "death", ...at, unit: pu, lost: cu ? 0 : Math.max(0, unitHealthValue(pu)) });
        } else if (pu && cu && pu.uid === cu.uid) {
          const delta = unitHealthValue(cu) - unitHealthValue(pu);
          if (delta !== 0) out.push({ kind: "health", ...at, delta });
        }
      }
    }
  }
  return out;
}

/** Wait before a hit shows: the lunge has to get there first. */
export function impactDelay(label: string | undefined): number {
  return animationsEnabled() && label && parseCombatLunge(label) ? IMPACT_MS : 0;
}

export function playBoardAnimations(opts: PlayAnimOpts): void {
  const { board, fxLayer, events, label, bottom } = opts;
  cancelBoardAnimations(board, fxLayer);
  if (!animationsEnabled()) return;

  const combat = label ? parseCombatLunge(label) : null;
  const delay = impactDelay(label);
  /** Cards that fell this step: their space is already empty, so the ghost lunges instead. */
  const ghosts = new Map<Element, HTMLElement>();

  for (const e of events) {
    if (e.kind === "barrier") {
      const bar = barrierEl(board, e.p, e.l);
      if (!bar) continue;
      popAt(fxLayer, bar, e.delta, delay);
      if (e.delta < 0) {
        shake(bar, e.delta, delay);
        flash(bar, e.delta, delay);
      }
      if (e.broken) playBreak(fxLayer, bar, delay);
      const fill = bar.querySelector(".hp-fill");
      if (fill instanceof HTMLElement) playBar(fill, e.fromPct, e.toPct, delay);
      continue;
    }
    const cell = spaceEl(board, e.p, e.l, e.s);
    if (!cell) continue;
    if (e.kind === "flip") {
      if (cell.classList.contains("unit")) playFlip(cell, fxLayer);
    } else if (e.kind === "summon") {
      if (cell.classList.contains("unit")) playSummon(cell);
    } else if (e.kind === "death") {
      const ghost = playDeath(fxLayer, cell, e.unit, delay);
      ghosts.set(cell, ghost);
      if (e.lost > 0) {
        flash(ghost, e.lost, delay);
        popAt(fxLayer, cell, -e.lost, delay);
      }
    } else {
      popAt(fxLayer, cell, e.delta, delay);
      if (e.delta < 0) {
        shake(cell, e.delta, delay);
        flash(cell, e.delta, delay);
      }
    }
  }
  if (combat) playLunge(board, bottom, combat, ghosts);
}
