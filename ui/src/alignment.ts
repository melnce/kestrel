import type { CatalogCard } from "./types.ts";

function esc(s: string): string {
  return s.replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" })[c]!);
}

const TITLES: Record<string, string> = {
  good: "Good",
  evil: "Evil",
  neutral: "Neutral",
};

const ICONS: Record<string, string> = {
  good: "☀",
  evil: "☾",
  neutral: "○",
};

let byId = new Map<string, string>();

export function initAlignments(cards: CatalogCard[]): void {
  byId = new Map(cards.map((c) => [c.id, c.alignment]));
}

export function normalizeAlignment(raw: string | undefined): string {
  const a = (raw ?? "neutral").toLowerCase();
  return a === "good" || a === "evil" ? a : "neutral";
}

export function alignmentForId(id: string, fallback?: string): string {
  return normalizeAlignment(byId.get(id) ?? fallback);
}

export function alignmentTitle(alignment: string): string {
  return TITLES[normalizeAlignment(alignment)] ?? "Neutral";
}

export function alignmentIcon(alignment: string): string {
  return ICONS[normalizeAlignment(alignment)] ?? ICONS.neutral;
}

/** Small chip for card faces (icon + full alignment name). */
export function alignmentFaceChip(alignment: string): string {
  const a = normalizeAlignment(alignment);
  return `<span class="align-chip align-${a}" title="${esc(alignmentTitle(a))} alignment"><span class="align-glyph" aria-hidden="true">${alignmentIcon(a)}</span><span class="align-word"> ${esc(alignmentTitle(a))}</span></span>`;
}

/** Chip for tooltip header (icon + name). */
export function alignmentTipChip(alignment: string): string {
  const a = normalizeAlignment(alignment);
  return `<span class="align-chip align-${a}"><span class="align-glyph" aria-hidden="true">${alignmentIcon(a)}</span> ${esc(alignmentTitle(a))}</span>`;
}

export function kindTitle(kind: string): string {
  return kind === "spell" ? "Spell" : "Unit";
}