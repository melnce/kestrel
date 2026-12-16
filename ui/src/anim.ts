/** Visual playback only. No plan/legal/bot logic. */

import { esc, unitHealthValue } from "./render.ts";
import type { GameView, UnitView } from "./types.ts";

export const ANIM_STORAGE_KEY = "kestrel.animations";

export const FLIP_MS = 350;
export const SUMMON_MS = 280;
export const LUNGE_MS = 300;
export const POP_MS = 620;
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

function popAt(layer: HTMLElement, anchor: Element, delta: number): void {
  if (delta === 0) return;
  const el = document.createElement("div");
  el.className = `anim-fx anim-pop ${delta < 0 ? "anim-pop-dmg" : "anim-pop-heal"}`;
  el.setAttribute("aria-hidden", "true");
  el.textContent = delta < 0 ? `${delta}` : `+${delta}`;
  const lr = layer.getBoundingClientRect();
  const ar = anchor.getBoundingClientRect();
  el.style.left = `${ar.left + ar.width / 2 - lr.left}px`;
  el.style.top = `${ar.top + ar.height * 0.18 - lr.top}px`;
  layer.appendChild(el);
  fxNodes.add(el);
  const anim = el.animate(
    [
      { transform: "translate(-50%, 4px)", opacity: 1 },
      { transform: "translate(-50%, -16px)", opacity: 0 },
    ],
    { duration: POP_MS, easing: "ease-out" },
  );
  track(anim, () => clearFxNode(el));
}

function shake(el: HTMLElement): void {
  track(
    el.animate(
      [
        { transform: "translateX(0)" },
        { transform: "translateX(-3px)" },
        { transform: "translateX(3px)" },
        { transform: "translateX(-2px)" },
        { transform: "translateX(0)" },
      ],
      { duration: SHAKE_MS, easing: "ease-in-out", composite: "add" },
    ),
  );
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

function playDeath(layer: HTMLElement, anchor: Element, u: UnitView): void {
  const ownerClass = u.owner === 0 ? "owner-a" : "owner-b";
  const side = u.owner === 0 ? "A" : "B";
  const ghost = overlayAt(layer, anchor, `anim-fx anim-death ${ownerClass}`);
  ghost.innerHTML = `<span class="owner-tag">${side}</span><span class="card-name">${esc(u.name)}</span>`;
  track(
    ghost.animate(
      [
        { transform: "scale(1)", opacity: 1 },
        { transform: "scale(0.72)", opacity: 0 },
      ],
      { duration: DEATH_MS, easing: "ease-in" },
    ),
    () => clearFxNode(ghost),
  );
}

function playLunge(board: HTMLElement, bottom: 0 | 1, info: CombatLunge): void {
  const top = (1 - bottom) as 0 | 1;
  for (const p of info.attackers) {
    const el = spaceEl(board, p, info.l, info.s);
    if (!el || !el.classList.contains("unit")) continue;
    let dy: number;
    if (info.target?.kind === "barrier") {
      dy = info.target.p === top ? -14 : 14;
    } else {
      const towardBottom = p !== bottom;
      dy = towardBottom ? 14 : -14;
    }
    track(
      el.animate(
        [
          { transform: "translate(0, 0)" },
          { transform: `translate(0, ${dy}px)`, offset: 0.42 },
          { transform: "translate(0, 0)" },
        ],
        { duration: LUNGE_MS, easing: "ease-in-out", composite: "add" },
      ),
    );
  }
}

function playBar(fill: HTMLElement, fromPct: number, toPct: number): void {
  const from = `${Math.max(0, Math.min(100, fromPct))}%`;
  const to = `${Math.max(0, Math.min(100, toPct))}%`;
  track(fill.animate([{ width: from }, { width: to }], { duration: BAR_MS, easing: "ease-out" }));
}

function barrierPct(b: { hp: number; max: number }): number {
  return b.max > 0 ? (100 * b.hp) / b.max : 0;
}

export type PlayAnimOpts = {
  board: HTMLElement;
  fxLayer: HTMLElement;
  prev?: GameView;
  cur: GameView;
  label?: string;
  bottom: 0 | 1;
};

export function playBoardAnimations(opts: PlayAnimOpts): void {
  const { board, fxLayer, prev, cur, label, bottom } = opts;
  cancelBoardAnimations(board, fxLayer);
  if (!animationsEnabled() || !prev) return;

  const combat = label ? parseCombatLunge(label) : null;
  if (combat) playLunge(board, bottom, combat);

  for (let p = 0; p < 2; p++) {
    for (let l = 0; l < 3; l++) {
      const pb = prev.players[p]!.barriers[l]!;
      const cb = cur.players[p]!.barriers[l]!;
      const hpDelta = cb.hp - pb.hp;
      if (hpDelta !== 0 || pb.max !== cb.max) {
        const bar = barrierEl(board, p, l);
        if (bar) {
          if (hpDelta !== 0) popAt(fxLayer, bar, hpDelta);
          if (hpDelta < 0) shake(bar);
          const fill = bar.querySelector(".hp-fill");
          if (fill instanceof HTMLElement) playBar(fill, barrierPct(pb), barrierPct(cb));
        }
      }
      for (let s = 0; s < 3; s++) {
        const pu = prev.board[p]![l]![s];
        const cu = cur.board[p]![l]![s];
        const pFd = fdAt(prev, p, l, s);
        const cFd = fdAt(cur, p, l, s);
        const cell = spaceEl(board, p, l, s);
        if (!cell) continue;

        if (pFd && cu && !cFd && cell.classList.contains("unit")) {
          playFlip(cell, fxLayer);
        } else if (!pu && !pFd && cu && !cFd && cell.classList.contains("unit")) {
          if (!uidPos(prev, cu.uid)) playSummon(cell);
        }

        if (pu && !cu && !cFd && !uidPos(cur, pu.uid)) {
          playDeath(fxLayer, cell, pu);
          const lost = unitHealthValue(pu);
          if (lost > 0) popAt(fxLayer, cell, -lost);
        }

        if (pu && cu && pu.uid === cu.uid) {
          const delta = unitHealthValue(cu) - unitHealthValue(pu);
          if (delta !== 0) {
            popAt(fxLayer, cell, delta);
            if (delta < 0) shake(cell);
          }
        } else if (pu && cu && pu.uid !== cu.uid) {
          if (!uidPos(cur, pu.uid)) playDeath(fxLayer, cell, pu);
          if (!pFd && !uidPos(prev, cu.uid) && cell.classList.contains("unit")) playSummon(cell);
        }
      }
    }
  }
}
