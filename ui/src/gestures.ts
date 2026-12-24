/**
 * Drag to play, and hold to read. Both feed the same picks as clicking, so
 * the engine's legal plays stay the only source of what is allowed.
 */

const DRAG_PX = 8;
const HOLD_MS = 380;

export type GestureHost = {
  /** True when this hand card or unit has a legal play right now. */
  canDrag: (source: HTMLElement) => boolean;
  /** Select the source, so its legal targets light up. */
  pickUp: (source: HTMLElement) => void;
  /** Dropped on a lit target, on the open board, or (null) back off the board. */
  drop: (target: HTMLElement | "board" | null) => void;
  /** Show the card text for an element, or hide it. */
  read: (el: HTMLElement | null) => void;
};

type Press = {
  id: number;
  touch: boolean;
  x: number;
  y: number;
  source: HTMLElement | null;
  readable: HTMLElement | null;
  mode: "pending" | "drag" | "read";
  timer: number;
};

let lastPointer = "mouse";

/** Chrome replays taps as hover events; callers use this to ignore them. */
export function lastPointerWasTouch(): boolean {
  return lastPointer === "touch";
}

function readableAt(x: number, y: number): HTMLElement | null {
  const el = document.elementFromPoint(x, y);
  const hit = el?.closest<HTMLElement>("[data-text]");
  if (hit) return hit;
  // Planned hand cards are disabled buttons, which swallow pointer events.
  for (const c of document.querySelectorAll<HTMLElement>("#table .card[data-text]:disabled")) {
    const r = c.getBoundingClientRect();
    if (x >= r.left && x <= r.right && y >= r.top && y <= r.bottom) return c;
  }
  return null;
}

export function initGestures(table: HTMLElement, host: GestureHost): void {
  let press: Press | null = null;
  let ghost: HTMLElement | null = null;
  let hover: Element | null = null;
  let swallowClick = false;

  const setHover = (el: Element | null): void => {
    if (hover === el) return;
    hover?.classList.remove("drop-hover");
    hover = el;
    hover?.classList.add("drop-hover");
  };

  const targetAt = (x: number, y: number): HTMLElement | "board" | null => {
    const el = document.elementFromPoint(x, y);
    const lit = el?.closest<HTMLElement>("#board .highlight");
    if (lit) return lit;
    return el?.closest("#board") ? "board" : null;
  };

  const finish = (): void => {
    if (press) window.clearTimeout(press.timer);
    press = null;
    ghost?.remove();
    ghost = null;
    setHover(null);
    document.body.classList.remove("dragging");
  };

  // The browser may still send a click for this press; the next press clears the flag.
  const swallowNextClick = (): void => {
    swallowClick = true;
  };

  const startDrag = (source: HTMLElement): void => {
    if (!press) return;
    window.clearTimeout(press.timer);
    press.mode = "drag";
    const r = source.getBoundingClientRect();
    ghost = source.cloneNode(true) as HTMLElement;
    ghost.id = "dragGhost";
    ghost.removeAttribute("data-act");
    ghost.removeAttribute("data-uid");
    ghost.removeAttribute("data-text");
    ghost.setAttribute("aria-hidden", "true");
    ghost.style.width = `${r.width}px`;
    ghost.style.height = `${r.height}px`;
    host.read(null);
    host.pickUp(source);
    document.body.append(ghost);
    document.body.classList.add("dragging");
    // Picking up repaints the hand, so the capture has to sit on a stable node.
    table.setPointerCapture(press.id);
  };

  document.addEventListener(
    "pointerdown",
    (ev) => {
      lastPointer = ev.pointerType;
      swallowClick = false;
      if (press) {
        if (press.mode === "drag") host.drop(null);
        finish();
        return;
      }
      if (!ev.isPrimary || ev.button !== 0) return;
      const at = (ev.target as Element).closest<HTMLElement>("#table [data-act='hand'], #table [data-act='space']");
      const touch = ev.pointerType === "touch";
      const p: Press = {
        id: ev.pointerId,
        touch,
        x: ev.clientX,
        y: ev.clientY,
        source: at && host.canDrag(at) ? at : null,
        readable: touch ? readableAt(ev.clientX, ev.clientY) : null,
        mode: "pending",
        timer: 0,
      };
      press = p;
      if (p.readable) {
        p.timer = window.setTimeout(() => {
          if (press !== p || p.mode !== "pending") return;
          p.mode = "read";
          host.read(p.readable);
        }, HOLD_MS);
      }
    },
    true,
  );

  document.addEventListener("pointermove", (ev) => {
    if (!press || ev.pointerId !== press.id) return;
    if (press.mode === "read") {
      const el = readableAt(ev.clientX, ev.clientY);
      if (el) host.read(el);
      return;
    }
    if (press.mode === "pending") {
      if (Math.hypot(ev.clientX - press.x, ev.clientY - press.y) < DRAG_PX) return;
      if (press.source?.isConnected) startDrag(press.source);
      else return finish();
    }
    if (!ghost) return;
    // A finger covers the card, so hold the ghost a little above it.
    const lift = press.touch ? 0.85 : 0.5;
    ghost.style.transform = `translate(${ev.clientX - ghost.offsetWidth / 2}px, ${ev.clientY - ghost.offsetHeight * lift}px)`;
    const t = targetAt(ev.clientX, ev.clientY);
    setHover(t === "board" ? null : t);
  });

  document.addEventListener("pointerup", (ev) => {
    if (!press || ev.pointerId !== press.id) return;
    const mode = press.mode;
    finish();
    if (mode === "read") {
      host.read(null);
      swallowNextClick();
    } else if (mode === "drag") {
      host.drop(targetAt(ev.clientX, ev.clientY));
      swallowNextClick();
    }
  });

  document.addEventListener("pointercancel", (ev) => {
    if (!press || ev.pointerId !== press.id) return;
    const mode = press.mode;
    finish();
    if (mode === "read") host.read(null);
    if (mode === "drag") host.drop(null);
  });

  document.addEventListener(
    "click",
    (ev) => {
      if (!swallowClick || !ev.isTrusted) return;
      swallowClick = false;
      ev.stopPropagation();
      ev.preventDefault();
    },
    true,
  );

  // Holding a card must not open Android's long-press menu.
  document.addEventListener("contextmenu", (ev) => {
    if (lastPointerWasTouch() && (ev.target as Element).closest("[data-text], #table")) ev.preventDefault();
  });
}
