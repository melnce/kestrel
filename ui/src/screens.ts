/** Markup for the start screen and the result screen. No game logic. */

import { alignmentForId, alignmentTitle } from "./alignment.ts";
import { artImgHtml } from "./art.ts";
import { esc } from "./cardText.ts";
import type { RecentGame } from "./storage.ts";
import type { Catalog, CatalogCard, CatalogDeck, GameView, Mode } from "./types.ts";

function cardOf(cat: Catalog, id: string): CatalogCard | undefined {
  return cat.cards.find((c) => c.id === id);
}

function tipAttrs(c: CatalogCard): string {
  const text = [c.gameStart || c.legendaryPower, c.text].filter(Boolean).join("\n") || c.name;
  const stats = c.kind === "unit" ? `Cost ${c.cost}\nAttack ${c.power}\nHealth ${c.health}` : `Cost ${c.cost}`;
  return `data-card-name="${esc(c.name)}" data-card-id="${esc(c.id)}" data-kind="${esc(c.kind)}" data-alignment="${esc(alignmentForId(c.id, c.alignment))}" data-text="${esc(text)}" data-tip-stats="${esc(stats)}"`;
}

/** Who sits where, as shown on the two deck panels. */
export function seatRoles(mode: Mode, humanSide: string): [string, string] {
  if (mode === "watch") return ["Bot A", "Bot B"];
  if (mode === "hotseat") return ["Player A", "Player B"];
  if (humanSide === "coin") return ["You or bot", "You or bot"];
  return humanSide === "b" ? ["Bot", "You"] : ["You", "Bot"];
}

const CURVE_MAX = 7;

function curveHtml(cards: CatalogCard[]): string {
  const bins = Array.from({ length: CURVE_MAX + 1 }, () => 0);
  for (const c of cards) bins[Math.min(CURVE_MAX, c.cost)]! += 1;
  const top = Math.max(1, ...bins);
  const label = bins.map((n, i) => `${n} at ${i}${i === CURVE_MAX ? " or more" : ""}`).join(", ");
  const bars = bins
    .map(
      (n, i) =>
        `<span class="curve-col"><i style="--h:${(n / top).toFixed(3)}"></i><b>${i}${i === CURVE_MAX ? "+" : ""}</b></span>`,
    )
    .join("");
  return `<div class="deck-curve" role="img" aria-label="Cards by cost: ${label}">${bars}</div>`;
}

export function renderDeckPreview(el: HTMLElement, deck: CatalogDeck | undefined, cat: Catalog, role: string): void {
  if (!deck) {
    el.innerHTML = "";
    return;
  }
  const leg = cardOf(cat, deck.legendary);
  const counts = new Map<string, number>();
  for (const id of deck.cards) counts.set(id, (counts.get(id) ?? 0) + 1);
  const cards = [...counts.keys()]
    .map((id) => cardOf(cat, id))
    .filter((c): c is CatalogCard => c != null)
    .sort((a, b) => a.cost - b.cost || a.name.localeCompare(b.name));
  const thumbs = cards
    .map(
      (c) =>
        `<li class="deck-thumb" tabindex="0" ${tipAttrs(c)} aria-label="${esc(c.name)}, cost ${c.cost}, ${esc(alignmentTitle(c.alignment))}">
          <span class="deck-thumb-name">${esc(c.name)}</span>${artImgHtml(c.id)}<b class="cost-badge">${c.cost}</b></li>`,
    )
    .join("");
  el.innerHTML = `
    <div class="deck-hero" ${leg ? tipAttrs(leg) : ""}>
      ${artImgHtml(deck.legendary)}
      <span class="deck-role">${esc(role)}</span>
      <span class="deck-hero-name">${esc(leg?.name ?? deck.legendary)}</span>
    </div>
    <div class="deck-body">${curveHtml(cards)}<ul class="deck-thumbs">${thumbs}</ul></div>`;
}

const MODE_NAMES: Record<string, string> = { "vs-bot": "vs bot", hotseat: "Hot-seat", watch: "Bot game" };

export function recentGameHtml(g: RecentGame, cat: Catalog): string {
  const when = new Date(g.at).toLocaleString(undefined, {
    month: "short",
    day: "numeric",
    hour: "2-digit",
    minute: "2-digit",
  });
  const info = g.info;
  if (!info) return `<span class="recent-title">${esc(g.title)}</span><span class="recent-when">${esc(when)}</span>`;
  const win = info.outcome && info.outcome !== "draw" ? info.outcome.win : null;
  let result = win == null ? "Draw" : `${win === 0 ? "A" : "B"} won`;
  let tone = "even";
  if (win != null && info.human != null) {
    result = win === info.human ? "Won" : "Lost";
    tone = win === info.human ? "won" : "lost";
  }
  const names = info.legendaries.map((id) => cardOf(cat, id)?.name ?? id);
  const thumbs = info.legendaries
    .map((id) => `<span class="recent-thumb">${artImgHtml(id)}</span>`)
    .join("");
  return `<span class="recent-thumbs" aria-hidden="true">${thumbs}</span>
    <span class="recent-title">${esc(names[0]!)} vs ${esc(names[1]!)}</span>
    <span class="recent-result recent-${tone}">${result}</span>
    <span class="recent-when">${MODE_NAMES[info.mode] ?? esc(info.mode)}, round ${info.round}, ${esc(when)}</span>`;
}

export function renderOutcomeHero(
  el: HTMLElement,
  view: GameView,
  cat: Catalog,
  opts: { human: number | null; bottom: 0 | 1 },
): void {
  const o = view.outcome;
  const win = o && o !== "draw" ? o.win : null;
  let title = o === "draw" ? "Draw" : "Game over";
  let tone = "even";
  if (win != null && opts.human != null) {
    title = win === opts.human ? "Victory" : "Defeat";
    tone = win === opts.human ? "won" : "lost";
  }
  const side = (p: 0 | 1): string => {
    const pl = view.players[p];
    const name = cardOf(cat, pl.legendary)?.name ?? pl.legendary;
    const bars = pl.barriers
      .map((b) => `<span class="${b.hp <= 0 ? "gone" : b.respawned ? "respawned" : ""}">${Math.max(0, b.hp)}</span>`)
      .join("");
    return `<div class="outcome-side ${p === 0 ? "owner-a" : "owner-b"} ${win === p ? "winner-side" : win == null ? "" : "loser-side"}">
      <div class="outcome-art">${artImgHtml(pl.legendary)}</div>
      <strong>${esc(name)}</strong>
      <div class="outcome-bars" aria-label="Barrier health left: ${pl.barriers.map((b) => b.hp).join(", ")}">${bars}</div>
    </div>`;
  };
  const left = opts.bottom;
  const right = (1 - left) as 0 | 1;
  el.innerHTML = `${side(left)}
    <div class="outcome-mid outcome-${tone}"><h1>${title}</h1><span>Round ${view.round}</span></div>
    ${side(right)}`;
}
