import type { CardView, GameView, Plan, UnitView } from "./types.ts";
import { handCards, handCount, traitBadges } from "./types.ts";
import { describePlay, type Highlight as HL } from "./plan.ts";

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

function unitHtml(u: UnitView, bottom: number, extraClass: string, extraAttr: string): string {
  const you = u.owner === bottom;
  const ownerClass = u.owner === 0 ? "owner-a" : "owner-b";
  const who = you ? "Yours" : "Opponent";
  const side = u.owner === 0 ? "A" : "B";
  const badges = traitBadges(u.traits)
    .map((b) => `<span class="badge">${esc(b)}</span>`)
    .join("");
  return `<button type="button" class="space ${ownerClass} ${extraClass}" ${extraAttr}
      data-card-name="${esc(u.name)}" data-unit-name="${esc(u.name)}" data-uid="${u.uid}"
      data-text="${esc(u.text)}" aria-label="${who} (${side}) ${esc(u.name)} ${u.power} power, ${u.remaining} of ${u.health} health">
      <span class="who">${who} · ${side}</span>
      <span class="card-name">${esc(u.name)}</span>
      <span class="stats">⚔ ${u.power} / ❤ ${u.remaining}/${u.health}${u.damage ? ` (−${u.damage})` : ""}</span>
      <span class="badges">${badges}</span>
    </button>`;
}

export function renderBoard(
  el: HTMLElement,
  view: GameView,
  opts: { bottom: 0 | 1; highlights: HL[]; ghosts: { l: number; s: number; name: string }[] },
): void {
  const top = (1 - opts.bottom) as 0 | 1;
  const lanes: string[] = [];
  for (let l = 0; l < 3; l++) {
    const loc = view.locations[l]!;
    const locBody = loc.revealed
      ? `<span class="card-name">${esc(loc.name ?? "Location")}</span><span class="who">${esc(loc.text ?? "")}</span>`
      : `<span class="card-name">Unrevealed</span><span class="who">Hidden location</span>`;
    const spaces = (p: 0 | 1, row: "top" | "bottom"): string => {
      const bits: string[] = [];
      for (let s = 0; s < 3; s++) {
        const u = view.board[p][l]![s];
        const hl = isHl(opts.highlights, "space", p, l, s);
        const ghost = p === opts.bottom ? opts.ghosts.find((g) => g.l === l && g.s === s) : undefined;
        const cls = [hl ? "highlight" : "", ghost && !u ? "ghost" : ""].join(" ");
        const reason = hl?.reason ?? (ghost ? "Planned unit" : "Empty space");
        const label = `${p === opts.bottom ? "Your" : "Opponent"} L${l} S${s}`;
        if (u) {
          bits.push(
            unitHtml(
              u,
              opts.bottom,
              cls,
              `data-act="space" data-p="${p}" data-l="${l}" data-s="${s}" data-uid="${u.uid}" aria-label="${label}: ${esc(u.name)}. ${reason}"`,
            ),
          );
        } else if (ghost) {
          bits.push(
            `<button type="button" class="space ghost ${cls}" data-act="space" data-p="${p}" data-l="${l}" data-s="${s}"
              aria-label="${label}: planned ${esc(ghost.name)}. ${reason}">
              <span class="who">Planned</span><span class="card-name">${esc(ghost.name)}</span>
            </button>`,
          );
        } else {
          bits.push(
            `<button type="button" class="space ${cls}" data-act="space" data-p="${p}" data-l="${l}" data-s="${s}"
              aria-label="${label}. ${reason}">
              <span class="who">${label}</span>
            </button>`,
          );
        }
      }
      void row;
      return `<div class="spaces">${bits.join("")}</div>`;
    };
    const bar = (p: 0 | 1): string => {
      const b = view.players[p].barriers[l]!;
      const hl = isHl(opts.highlights, "barrier", p, l);
      const who = p === opts.bottom ? "Your" : "Opponent";
      const side = p === 0 ? "A" : "B";
      const resp = b.respawned ? "respawned" : "original";
      return `<button type="button" class="barrier ${hl ? "highlight" : ""} ${b.respawned ? "respawned" : ""}"
        data-act="barrier" data-p="${p}" data-l="${l}"
        aria-label="${who} (${side}) barrier at L${l}: ${b.hp} of ${b.max} HP, ${resp}${hl ? ". Legal barrier target" : ""}">
        <span class="who">${who} · ${side} barrier</span>
        ❤ ${b.hp}/${b.max}${b.respawned ? " · respawned" : ""}
      </button>`;
    };
    lanes.push(`<div class="lane">
      ${spaces(top, "top")}
      <div class="mid">
        ${bar(top)}
        <div class="loc-card ${loc.revealed ? "" : "hidden"}">${locBody}</div>
        ${bar(opts.bottom)}
      </div>
      ${spaces(opts.bottom, "bottom")}
    </div>`);
  }
  el.innerHTML = lanes.join("");
}

function cardFace(c: CardView, extra: string, owner: 0 | 1 | null, selected: boolean): string {
  const badges = traitBadges(c.traits)
    .map((b) => `<span class="badge">${esc(b)}</span>`)
    .join("");
  const ownerClass = owner === 0 ? "owner-a" : owner === 1 ? "owner-b" : "";
  const stats =
    c.kind === "unit" ? `⚔ ${c.power} / ❤ ${c.health}` : "Spell";
  return `<button type="button" class="card ${ownerClass} ${selected ? "highlight" : ""}" ${extra}
      data-card-name="${esc(c.name)}" data-kind="${esc(c.kind)}" data-text="${esc(c.text)}"
      aria-label="${esc(c.name)}, cost ${c.cost}, ${stats}">
      <span class="who">Cost ${c.cost}</span>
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
      return `<button type="button" class="card back" aria-label="${opts.ownerLabel} face-down card ${i + 1} of ${n}">Face-down card</button>`;
    }).join("");
    el.innerHTML = backs || `<span class="who">${opts.ownerLabel}: empty hand</span>`;
    return;
  }
  const cards = handCards(pl.hand);
  el.innerHTML = cards
    .map((c) => {
      const used = opts.used.includes(c.uid ?? -1);
      const extra = `data-act="hand" data-uid="${c.uid ?? ""}" data-owner="${player}" ${used ? "disabled" : ""}`;
      return cardFace(c, extra, player, (c.uid ?? null) === opts.selectedUid);
    })
    .join("");
}

export function renderPlanList(el: HTMLElement, plan: Plan, nameOf: (uid: number) => string): void {
  if (!plan.length) {
    el.innerHTML = `<span class="who">Plan is empty — Ready is legal.</span>`;
    return;
  }
  el.innerHTML = plan
    .map(
      (p, i) =>
        `<div class="plan-item">
          <span>${i + 1}. ${esc(describePlay(p, nameOf))}</span>
          <button type="button" data-act="undo-item" data-i="${i}" aria-label="Undo ${esc(describePlay(p, nameOf))}">Undo</button>
        </div>`,
    )
    .join("");
}

export function headerView(view: GameView | null, mode: string, version: string, acting: number | null): void {
  const round = document.getElementById("roundNumber")!;
  const pri = document.getElementById("priorityPlayer")!;
  const mana = document.getElementById("manaLeft")!;
  const phase = document.getElementById("phaseLabel")!;
  const modeEl = document.getElementById("modeLabel")!;
  const ver = document.getElementById("engineVersion")!;
  ver.textContent = version;
  modeEl.textContent = mode;
  if (!view) {
    round.textContent = "—";
    pri.textContent = "—";
    mana.textContent = "—";
    phase.textContent = "—";
    return;
  }
  round.textContent = String(view.round);
  pri.textContent = view.priority === 0 ? "A" : "B";
  const who = acting != null ? view.players[acting] : view.players[0];
  mana.textContent = view.phase === "Plan" ? `${who.mana}/${who.maxMana}` : "—";
  phase.textContent = view.phase;
}
