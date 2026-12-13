/** Runtime card art. The host is named only here. */

export const ART_BASE = "https://originsmeta.com/cards/art/";

const STORAGE_KEY = "kestrel.cardArt";
const failed = new Set<string>();

export function artUrl(cardId: string): string {
  return `${ART_BASE}${cardId}.webp`;
}

export function artEnabled(): boolean {
  try {
    const v = localStorage.getItem(STORAGE_KEY);
    if (v == null) return true;
    return v !== "0" && v !== "false";
  } catch {
    return true;
  }
}

export function setArtEnabled(on: boolean): void {
  try {
    localStorage.setItem(STORAGE_KEY, on ? "1" : "0");
  } catch {
    /* quota / private mode */
  }
}

export function artFailed(cardId: string): boolean {
  return failed.has(cardId);
}

export function markArtFailed(cardId: string): void {
  failed.add(cardId);
}

function escAttr(s: string): string {
  return s.replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" })[c]!);
}

/** Empty string when art is off, already failed, or id is missing. */
export function artImgHtml(cardId: string, extraClass = ""): string {
  if (!cardId || !artEnabled() || artFailed(cardId)) return "";
  const src = escAttr(artUrl(cardId));
  const cls = extraClass ? `card-art ${extraClass}` : "card-art";
  return `<img class="${cls}" src="${src}" alt="" loading="lazy" decoding="async" data-art-id="${escAttr(cardId)}">`;
}
