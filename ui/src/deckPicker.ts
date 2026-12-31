/** Deck picker: a searchable list over the deck selects, which stay the single source of the choice. */

import { artImgHtml } from "./art.ts";
import { esc } from "./cardText.ts";
import type { Catalog, CatalogCard, CatalogDeck } from "./types.ts";

type Side = "A" | "B";

type Entry = {
  deck: CatalogDeck;
  legendary: string;
  cards: CatalogCard[];
  group: string;
  haystack: string;
};

const GROUPS = ["My decks", "Starters", "Christmas Clash top 8", "Meta decks"] as const;

let entries: Entry[] = [];
/** Legendaries by number of decks, most first. */
let legendaries: { id: string; name: string; count: number }[] = [];
let side: Side = "A";
let legendaryFilter = "";

const $ = (id: string): HTMLElement => document.getElementById(id)!;
const selectOf = (s: Side): HTMLSelectElement => $(`deck${s}Select`) as HTMLSelectElement;
const dialog = (): HTMLDialogElement => $("deckPicker") as HTMLDialogElement;
const searchBox = (): HTMLInputElement => $("deckSearch") as HTMLInputElement;

function groupOf(d: CatalogDeck): string {
  if (d.mine) return GROUPS[0];
  if (d.clash) return GROUPS[2];
  return d.meta ? GROUPS[3] : GROUPS[1];
}

/** Lower case without accents or apostrophes, so "lil billy" finds "Li'l Billy Goat Gruff". */
function plain(s: string): string {
  return s
    .normalize("NFD")
    .replace(/[\u0300-\u036f'’]/g, "")
    .toLowerCase();
}

function buildEntries(cat: Catalog): void {
  const byId = new Map(cat.cards.map((c) => [c.id, c]));
  const counts = new Map<string, number>();
  for (const d of cat.decks) counts.set(d.legendary, (counts.get(d.legendary) ?? 0) + 1);
  legendaries = [...counts]
    .map(([id, count]) => ({ id, count, name: byId.get(id)?.name ?? id }))
    .sort((a, b) => b.count - a.count || a.name.localeCompare(b.name));
  const rank = new Map(legendaries.map((l, i) => [l.id, i]));
  entries = cat.decks.map((deck) => {
    const legendary = byId.get(deck.legendary)?.name ?? deck.legendary;
    const cards = deck.cards
      .map((id) => byId.get(id))
      .filter((c): c is CatalogCard => c != null)
      .sort((a, b) => a.cost - b.cost || a.name.localeCompare(b.name));
    return {
      deck,
      legendary,
      cards,
      group: groupOf(deck),
      haystack: plain([deck.name, legendary, ...cards.map((c) => c.name)].join("\n")),
    };
  });
  // Community lists run by Legendary; the short groups keep the catalog order.
  const metas = entries
    .filter((e) => e.deck.meta)
    .sort(
      (a, b) =>
        rank.get(a.deck.legendary)! - rank.get(b.deck.legendary)! || a.deck.name.localeCompare(b.deck.name),
    );
  entries = [...entries.filter((e) => !e.deck.meta), ...metas];
}

function rowHtml(e: Entry, current: string): string {
  const spells = e.cards.filter((c) => c.kind === "spell").length;
  const avg = e.cards.reduce((n, c) => n + c.cost, 0) / Math.max(1, e.cards.length);
  const thumbs = e.cards.map((c) => `<i>${artImgHtml(c.id)}</i>`).join("");
  const on = e.deck.file === current;
  return `<li><button type="button" class="deck-row" data-file="${esc(e.deck.file)}"${on ? ' aria-current="true"' : ""}>
    <span class="deck-row-art" aria-hidden="true">${artImgHtml(e.deck.legendary)}</span>
    <span class="deck-row-text">
      <strong>${esc(e.deck.name)}</strong>
      <span>${esc(e.legendary)}, ${spells} ${spells === 1 ? "spell" : "spells"}, average cost ${avg.toFixed(1)}</span>
    </span>
    <span class="deck-row-cards" aria-hidden="true">${thumbs}</span>
  </button></li>`;
}

function paintFilters(): void {
  const chip = (id: string, name: string, count: number, art: string): string =>
    `<button type="button" class="deck-chip" data-legendary="${esc(id)}" aria-pressed="${id === legendaryFilter}">${art}<span>${esc(name)}</span><b>${count}</b></button>`;
  $("deckFilters").innerHTML =
    chip("", "All", entries.length, "") +
    legendaries
      .map((l) => chip(l.id, l.name, l.count, `<span class="deck-chip-art" aria-hidden="true">${artImgHtml(l.id)}</span>`))
      .join("");
}

function paintList(): void {
  const words = plain(searchBox().value).split(/\s+/).filter(Boolean);
  const shown = entries.filter(
    (e) =>
      (!legendaryFilter || e.deck.legendary === legendaryFilter) && words.every((w) => e.haystack.includes(w)),
  );
  const current = selectOf(side).value;
  const list = $("deckList");
  list.innerHTML = shown.length
    ? GROUPS.map((g) => {
        const rows = shown.filter((e) => e.group === g);
        if (!rows.length) return "";
        return `<section aria-label="${g}"><h3>${g}</h3><ul>${rows.map((e) => rowHtml(e, current)).join("")}</ul></section>`;
      }).join("")
    : `<p class="deck-none">No deck matches. Clear the search or pick another Legendary.</p>`;
  list.scrollTop = 0;
}

function open(s: Side): void {
  side = s;
  legendaryFilter = "";
  searchBox().value = "";
  const role = document.querySelector(`#deck${s}Preview .deck-role`)?.textContent;
  $("deckPickerTitle").textContent = `Choose deck ${s}${role ? ` (${role})` : ""}`;
  dialog().dataset.side = s;
  paintFilters();
  paintList();
  dialog().showModal();
  const current = $("deckList").querySelector<HTMLElement>('[aria-current="true"]');
  current?.scrollIntoView({ block: "center" });
  // Focusing the search on a tablet would throw the on-screen keyboard over the list.
  if (window.matchMedia("(pointer: coarse)").matches) (current ?? $("deckPickerClose")).focus({ preventScroll: true });
  else searchBox().focus({ preventScroll: true });
}

function choose(file: string): void {
  const sel = selectOf(side);
  sel.value = file;
  dialog().close();
  sel.dispatchEvent(new Event("change", { bubbles: true }));
}

/** Show the chosen deck's name on both picker buttons. */
export function paintDeckButtons(cat: Catalog): void {
  for (const s of ["A", "B"] as const) {
    const file = selectOf(s).value;
    $(`deck${s}Name`).textContent = cat.decks.find((d) => d.file === file)?.name ?? "";
  }
}

export function initDeckPicker(cat: Catalog): void {
  buildEntries(cat);
  $("deckAOpen").addEventListener("click", () => open("A"));
  $("deckBOpen").addEventListener("click", () => open("B"));
  $("deckPickerClose").addEventListener("click", () => dialog().close());
  dialog().addEventListener("click", (ev) => {
    if (ev.target === dialog()) dialog().close();
  });
  searchBox().addEventListener("input", paintList);
  $("deckFilters").addEventListener("click", (ev) => {
    const b = (ev.target as HTMLElement).closest<HTMLElement>("[data-legendary]");
    if (!b) return;
    legendaryFilter = b.dataset.legendary!;
    for (const c of $("deckFilters").children) c.setAttribute("aria-pressed", String(c === b));
    paintList();
  });
  $("deckList").addEventListener("click", (ev) => {
    const b = (ev.target as HTMLElement).closest<HTMLElement>("[data-file]");
    if (b) choose(b.dataset.file!);
  });
  dialog().addEventListener("keydown", (ev) => {
    if (ev.key === "Enter" && ev.target === searchBox()) {
      ev.preventDefault();
      const rows = $("deckList").querySelectorAll<HTMLElement>("[data-file]");
      if (rows.length === 1) choose(rows[0]!.dataset.file!);
      else rows[0]?.focus();
      return;
    }
    if (ev.key !== "ArrowDown" && ev.key !== "ArrowUp") return;
    const rows = [...$("deckList").querySelectorAll<HTMLElement>("[data-file]")];
    const at = rows.indexOf(document.activeElement as HTMLElement);
    if (at < 0 && ev.target !== searchBox()) return;
    ev.preventDefault();
    const to = at + (ev.key === "ArrowDown" ? 1 : -1);
    if (to < 0) searchBox().focus();
    else rows[Math.min(to, rows.length - 1)]?.focus();
  });
}
