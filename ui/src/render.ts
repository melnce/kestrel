import { alignmentFaceChip, alignmentForId, alignmentTitle } from "./alignment.ts";
import { artImgHtml } from "./art.ts";
import type { CardView, GameView, Plan, UnitView } from "./types.ts";
import { handCards, handCount, playHandUid, traitBadges } from "./types.ts";
import { describePlay, type Highlight as HL } from "./plan.ts";

export type CellChange =
  | { kind: "space"; p: number; l: number; s: number; movedFrom?: { l: number; s: number } }
  | { kind: "barrier"; p: number; l: number };

/** Diff two god-views: spaces and barriers whose JSON state differs. No rules. */
export function viewDiff(prev: GameView | undefined, cur: GameView): CellChange[] {
  if (!prev) return [];
  const out: CellChange[] = [];
  const prevPos = new Map<number, { p: number; l: number; s: number }>();
  for (let p = 0; p < 2; p++) {
    for (let l = 0; l < 3; l++) {
      for (let s = 0; s < 3; s++) {
        const u = prev.board[p]![l]![s];
        if (u) prevPos.set(u.uid, { p, l, s });
      }
    }
  }
  for (let p = 0; p < 2; p++) {
    for (let l = 0; l < 3; l++) {
      const pb = prev.players[p]!.barriers[l]!;
      const cb = cur.players[p]!.barriers[l]!;
      if (pb.hp !== cb.hp || pb.max !== cb.max || pb.respawned !== cb.respawned) {
        out.push({ kind: "barrier", p, l });
      }
      for (let s = 0; s < 3; s++) {
        const pu = prev.board[p]![l]![s];
        const cu = cur.board[p]![l]![s];
        if (JSON.stringify(pu) !== JSON.stringify(cu)) {
          let movedFrom: { l: number; s: number } | undefined;
          if (cu) {
            const from = prevPos.get(cu.uid);
            if (from && (from.p !== p || from.l !== l || from.s !== s)) {
              movedFrom = { l: from.l, s: from.s };
            }
          }
          out.push({ kind: "space", p, l, s, movedFrom });
        }
      }
    }
  }
  return out;
}

function movedFromOf(
  changed: CellChange[],
  p: number,
  l: number,
  s: number,
): { l: number; s: number } | undefined {
  const c = changed.find((x) => x.kind === "space" && x.p === p && x.l === l && x.s === s);
  return c && c.kind === "space" ? c.movedFrom : undefined;
}

function isChanged(changed: CellChange[], kind: CellChange["kind"], p: number, l: number, s?: number): boolean {
  return changed.some((c) => {
    if (c.kind !== kind || c.p !== p || c.l !== l) return false;
    if (c.kind === "space") return c.s === s;
    return true;
  });
}

export function esc(s: string): string {
  return s.replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" })[c]!);
}

function isHl(hls: HL[], kind: HL["kind"], p: number, l: number, s?: number): HL | undefined {
  return hls.find((h) => {
    if (h.kind !== kind || h.p !== p || h.l !== l) return false;
    if (h.kind === "space") return h.s === s;
    return true;
  });
}

function ownerLetter(owner: number): "A" | "B" {
  return owner === 0 ? "A" : "B";
}

function unitHtml(u: UnitView, bottom: number, extraClass: string, extraAttr: string): string {
  const you = u.owner === bottom;
  const ownerClass = u.owner === 0 ? "owner-a" : "owner-b";
  const who = you ? "Yours" : "Opponent";
  const side = ownerLetter(u.owner);
  const badges = traitBadges(u.traits)
    .map((b) => `<span class="badge">${esc(b)}</span>`)
    .join("");
  const powClass = u.basePower !== undefined && u.basePower !== u.power ? "pow modified" : "pow";
  const hpClass = u.damage ? "hp dmg" : u.baseHealth !== undefined && u.baseHealth !== u.health ? "hp modified" : "hp";
  const align = alignmentForId(u.id);
  const art = artImgHtml(u.id);
  const hasArt = art ? "has-art" : "";
  return `<button type="button" class="space unit ${ownerClass} ${hasArt} ${extraClass}" ${extraAttr}
      data-card-name="${esc(u.name)}" data-unit-name="${esc(u.name)}" data-uid="${u.uid}" data-card-id="${esc(u.id)}"
      data-kind="unit" data-alignment="${esc(align)}"
      data-text="${esc(u.text)}" aria-label="${who} (${side}) ${esc(u.name)}, ${esc(alignmentTitle(align))}, ${u.power} power, ${u.remaining} of ${u.health} health">
      ${art}
      <span class="align-face">${alignmentFaceChip(align)}</span>
      <span class="owner-tag" aria-hidden="true">${side}</span>
      <span class="who">${who} · ${side}</span>
      <span class="card-name">${esc(u.name)}</span>
      <span class="stats"><span class="${powClass}">⚔ ${u.power}</span> <span class="${hpClass}">❤ ${u.remaining}/${u.health}</span></span>
      <span class="badges">${badges}</span>
    </button>`;
}

function barrierHtml(
  view: GameView,
  p: 0 | 1,
  l: number,
  bottom: number,
  highlights: HL[],
  changed: CellChange[],
): string {
  const b = view.players[p].barriers[l]!;
  const hl = isHl(highlights, "barrier", p, l);
  const ch = isChanged(changed, "barrier", p, l);
  const who = p === bottom ? "Your" : "Opponent";
  const side = ownerLetter(p);
  const resp = b.respawned ? "respawned" : "original";
  const pct = b.max > 0 ? Math.max(0, Math.min(100, (100 * b.hp) / b.max)) : 0;
  const hpLabel = b.respawned ? `${b.hp}/${b.max}` : `${b.hp}/${b.max}`;
  return `<button type="button" class="barrier ${hl ? "highlight" : ""} ${ch ? "changed" : ""} ${b.respawned ? "respawned" : ""} ${p === 0 ? "owner-a" : "owner-b"}"
        data-act="barrier" data-p="${p}" data-l="${l}"
        aria-label="${who} (${side}) barrier at L${l}: ${b.hp} of ${b.max} HP, ${resp}${hl ? ". Legal barrier target" : ""}">
        <span class="owner-tag" aria-hidden="true">${side}</span>
        <span class="hp-readout">${hpLabel}${b.respawned ? " <span class=\"respawn-mark\" title=\"respawned\">↺</span>" : ""}</span>
        <span class="hp-track" aria-hidden="true"><span class="hp-fill" style="width:${pct}%"></span></span>
      </button>`;
}

export function renderBoard(
  el: HTMLElement,
  view: GameView,
  opts: {
    bottom: 0 | 1;
    highlights: HL[];
    ghosts: { l: number; s: number; name: string; id?: string }[];
    changed?: CellChange[];
  },
): void {
  const top = (1 - opts.bottom) as 0 | 1;
  const changed = opts.changed ?? [];
  const lanes: string[] = [];
  for (let l = 0; l < 3; l++) {
    const loc = view.locations[l]!;
    const locBody = loc.revealed
      ? `<span class="card-name">${esc(loc.name ?? "Location")}</span><span class="loc-text">${esc(loc.text ?? "")}</span>`
      : `<span class="card-name">Unrevealed (reveals round ${l + 1})</span>`;
    const spaces = (p: 0 | 1): string => {
      const bits: string[] = [];
      for (let s = 0; s < 3; s++) {
        const u = view.board[p][l]![s];
        const hl = isHl(opts.highlights, "space", p, l, s);
        const ch = isChanged(changed, "space", p, l, s);
        const moved = movedFromOf(changed, p, l, s);
        const movedNote = moved ? `moved from L${moved.l} S${moved.s}` : "";
        const ghost = p === opts.bottom ? opts.ghosts.find((g) => g.l === l && g.s === s) : undefined;
        const cls = [hl ? "highlight" : "", ch ? "changed" : "", ghost && !u ? "ghost" : ""].join(" ");
        const reason = hl?.reason ?? (ghost ? "Planned unit" : "Empty space");
        const label = `${p === opts.bottom ? "Your" : "Opponent"} L${l} S${s}`;
        const movedAttr = movedNote
          ? ` data-moved-from="L${moved!.l} S${moved!.s}" title="${esc(movedNote)}"`
          : "";
        if (u) {
          bits.push(
            unitHtml(
              u,
              opts.bottom,
              cls,
              `data-act="space" data-p="${p}" data-l="${l}" data-s="${s}" data-uid="${u.uid}"${movedAttr} aria-label="${label}: ${esc(u.name)}. ${reason}${movedNote ? `. ${movedNote}` : ""}"`,
            ),
          );
        } else if (ghost) {
          const art = artImgHtml(ghost.id ?? "");
          const hasArt = art ? "has-art" : "";
          bits.push(
            `<button type="button" class="space ghost ${hasArt} ${cls}" data-act="space" data-p="${p}" data-l="${l}" data-s="${s}"
              data-card-id="${esc(ghost.id ?? "")}"
              aria-label="${label}: planned ${esc(ghost.name)}. ${reason}">
              ${art}
              <span class="who">Planned</span><span class="card-name">${esc(ghost.name)}</span>
            </button>`,
          );
        } else {
          bits.push(
            `<button type="button" class="space empty ${cls}" data-act="space" data-p="${p}" data-l="${l}" data-s="${s}"
              aria-label="${label}. ${reason}"></button>`,
          );
        }
      }
      return `<div class="spaces">${bits.join("")}</div>`;
    };
    lanes.push(`<div class="lane">
      ${spaces(top)}
      <div class="loc-card ${loc.revealed ? "" : "hidden"}">${locBody}</div>
      <div class="barrier-row">
        ${barrierHtml(view, top, l, opts.bottom, opts.highlights, changed)}
        ${barrierHtml(view, opts.bottom, l, opts.bottom, opts.highlights, changed)}
      </div>
      ${spaces(opts.bottom)}
    </div>`);
  }
  el.innerHTML = lanes.join("");
}

function cardFace(c: CardView, extra: string, owner: 0 | 1 | null, selected: boolean): string {
  const badges = traitBadges(c.traits)
    .map((b) => `<span class="badge">${esc(b)}</span>`)
    .join("");
  const ownerClass = owner === 0 ? "owner-a" : owner === 1 ? "owner-b" : "";
  const costClass =
    c.printedCost !== undefined && c.printedCost !== c.cost ? "cost-badge modified" : "cost-badge";
  const stats =
    c.kind === "unit"
      ? `<span class="pow">⚔ ${c.power}</span> <span class="hp">❤ ${c.health}</span>`
      : `<span class="spell-kind">Spell</span>`;
  const align = alignmentForId(c.id, c.alignment);
  const art = artImgHtml(c.id);
  const hasArt = art ? "has-art" : "";
  return `<button type="button" class="card ${ownerClass} ${hasArt} ${selected ? "highlight" : ""}" ${extra}
      data-card-name="${esc(c.name)}" data-card-id="${esc(c.id)}" data-kind="${esc(c.kind)}" data-alignment="${esc(align)}"
      data-text="${esc(c.text)}"
      aria-label="${esc(c.name)}, ${esc(alignmentTitle(align))}, cost ${c.cost}, ${c.kind === "unit" ? `${c.power} power ${c.health} health` : "spell"}">
      ${art}
      <span class="${costClass}">${c.cost}</span>
      <span class="align-face">${alignmentFaceChip(align)}</span>
      <span class="card-name">${esc(c.name)}</span>
      <span class="stats">${stats}</span>
      <span class="badges">${badges}</span>
    </button>`;
}

export function renderHand(
  el: HTMLElement,
  view: GameView,
  player: 0 | 1,
  opts: { hidden: boolean; selectedUid: number | null; used: number[]; ownerLabel: string },
): void {
  const pl = view.players[player];
  if (opts.hidden) {
    const n = handCount(pl.hand);
    const backs = Array.from({ length: n }, (_, i) => {
      return `<button type="button" class="card back" aria-label="${opts.ownerLabel} face-down card ${i + 1} of ${n}"></button>`;
    }).join("");
    el.innerHTML = `<div class="hand-inner">${backs || `<span class="who">${opts.ownerLabel}: empty hand</span>`}</div>`;
    return;
  }
  const cards = handCards(pl.hand);
  el.innerHTML = `<div class="hand-inner">${cards
    .map((c) => {
      const used = opts.used.includes(c.uid ?? -1);
      const extra = `data-act="hand" data-uid="${c.uid ?? ""}" data-owner="${player}" ${used ? "disabled" : ""}`;
      return cardFace(c, extra, player, (c.uid ?? null) === opts.selectedUid);
    })
    .join("")}</div>`;
}

export function renderPlanList(el: HTMLElement, plan: Plan, nameOf: (uid: number) => string): void {
  if (!plan.length) {
    el.innerHTML = `<span class="who">Plan is empty — Ready is legal.</span>`;
    return;
  }
  el.innerHTML = plan
    .map((p, i) => {
      const hand = playHandUid(p);
      const handAttr = hand != null ? ` data-hand-uid="${hand}"` : "";
      return `<div class="plan-item"${handAttr}>
          <span>${i + 1}. ${esc(describePlay(p, nameOf))}</span>
          <button type="button" data-act="undo-item" data-i="${i}" aria-label="Undo ${esc(describePlay(p, nameOf))}">Undo</button>
        </div>`;
    })
    .join("");
}

export function headerView(
  view: GameView | null,
  mode: string,
  version: string,
  acting: number | null,
  planManaLeft: number | null = null,
): void {
  const round = document.getElementById("roundNumber")!;
  const pri = document.getElementById("priorityPlayer")!;
  const mana = document.getElementById("manaLeft")!;
  const phase = document.getElementById("phaseLabel")!;
  const modeEl = document.getElementById("modeLabel")!;
  const ver = document.getElementById("engineVersion")!;
  ver.textContent = version;
  modeEl.textContent = mode;
  const orderEl = document.getElementById("revealOrderHeader");
  if (!view) {
    round.textContent = "—";
    pri.textContent = "—";
    mana.textContent = "—";
    phase.textContent = "—";
    if (orderEl) orderEl.textContent = "—";
    const planMana = document.getElementById("planMana");
    if (planMana) planMana.textContent = "—";
    return;
  }
  round.textContent = String(view.round);
  pri.textContent = view.priority === 0 ? "A" : "B";
  if (orderEl) {
    const who = view.priority === 0 ? "A" : "B";
    const n = view.round === 0 ? 1 : view.round;
    orderEl.textContent = `Round ${n}: ${who} reveals first`;
  }
  const who = acting != null ? view.players[acting] : view.players[0];
  let manaText = "—";
  if (view.phase === "Plan") {
    manaText =
      planManaLeft != null ? `${planManaLeft}/${who.mana}` : `${who.mana}/${who.maxMana}`;
  }
  mana.textContent = manaText;
  const planMana = document.getElementById("planMana");
  if (planMana) planMana.textContent = manaText;
  phase.textContent = view.phase;
}
