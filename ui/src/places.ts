/** 1-based lane and space names for people. Engine data stays 0-based. */

/** Lane index 0..2 → "L1".."L3". */
export function laneName(l: number): string {
  return `L${l + 1}`;
}

/** Lane and space indices 0..2 → "L1 S1".."L3 S3". */
export function placeName(l: number, s: number): string {
  return `${laneName(l)} S${s + 1}`;
}

/**
 * Rewrite engine step labels for the screen: `L0 S2` → `L1 S3`,
 * `L1 barrier` → `L2 barrier`. Not idempotent — call once, at display.
 * Card names are left alone: only whole-word `L[0-2] S[0-2]` or `L[0-2] barrier`.
 */
export function humanPlaces(label: string): string {
  return label
    .replace(/\bL([0-2]) S([0-2])\b/g, (_m, l: string, s: string) => placeName(Number(l), Number(s)))
    .replace(/\bL([0-2]) barrier\b/g, (_m, l: string) => `${laneName(Number(l))} barrier`);
}
