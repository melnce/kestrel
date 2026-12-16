/** Escape user text before wrapping spans. Re-exported from render.ts. */
export function esc(s: string): string {
  return s.replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" })[c]!);
}

export const KEYWORDS = [
  "Double Attack",
  "First Strike",
  "Deathtouch",
  "Defender",
  "Trample",
  "Rebirth",
  "Shield",
  "Stun",
  "Snipe",
  "Move",
] as const;

function svg(inner: string): string {
  return `<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 16 16" width="1em" height="1em" aria-hidden="true">${inner}</svg>`;
}

/** Simple shapes (not game art). Swap values here to restyle later. */
export const KEYWORD_ICONS: Record<string, string> = {
  shield: svg(
    `<polygon points="8,1.2 14.2,4.4 14.2,10.6 8,14.8 1.8,10.6 1.8,4.4" fill="#6d5cff"/><polygon points="8,3.1 12.4,5.3 12.4,10 8,12.6 3.6,10 3.6,5.3" fill="#9b8cff"/><circle cx="8" cy="8.1" r="2.05" fill="#dcd6ff"/>`,
  ),
  defender: svg(
    `<path d="M8 1.3l5.6 2.1v5.1c0 3.3-2.3 5.5-5.6 6.2C4.7 14 2.4 11.8 2.4 8.5V3.4L8 1.3z" fill="#3b7dff"/><path d="M8 3.1l3.6 1.3v3.6c0 2.1-1.4 3.6-3.6 4.1-2.2-.5-3.6-2-3.6-4.1V4.4L8 3.1z" fill="#7eb0ff"/>`,
  ),
  trample: svg(
    `<path d="M8.1 14.6c-3.2 0-5-2.3-5-5.1 0-2.6 2.2-4.2 2.6-6.7 1.6 1.7 3.1 1.1 4.5 3.3 1.2-.8 1.8.3 1.9 2.3 0 3.2-1.8 6.2-4 6.2z" fill="#ff8a22"/><path d="M7.2 8.2c.3-1.6 1.2-2.7 1.8-3.6-.1 1.4.6 2.2 1.2 3.1-.9.2-1.6.9-1.8 1.8-.6.1-1 .2-1.2-1.3z" fill="#ffd27a"/>`,
  ),
  "first-strike": svg(
    `<path d="M8.2 1.2l1.3 3.3 2.1.3-1.9 2.1.6 2.6-2.1-1.4-2.1 1.4.6-2.6-1.9-2.1 2.1-.3z" fill="#f0c14a"/><rect x="7.35" y="8.4" width="1.3" height="5.4" rx="0.4" fill="#e8b84a"/><rect x="5.6" y="13.2" width="4.8" height="1.3" rx="0.4" fill="#d4a017"/>`,
  ),
  snipe: svg(
    `<circle cx="8" cy="8" r="5.2" fill="none" stroke="#ff5aa5" stroke-width="1.6"/><circle cx="8" cy="8" r="1.5" fill="#ff5aa5"/><path d="M8 1.4v2.3M8 12.3v2.3M1.4 8h2.3M12.3 8h2.3" stroke="#ff5aa5" stroke-width="1.5" stroke-linecap="round"/>`,
  ),
  move: svg(
    `<path fill="none" stroke="#8cc4ff" stroke-width="1.2" stroke-linecap="round" d="M.65 6.15h2.05M.5 7.8h2.35M.7 9.45h2"/><path fill="#4aa3ff" d="M3.45 9.05c.18-2.5 2.15-4.3 4.65-4.3h1.4c.55 0 .92.38.98.9.08.5.42.8.92.8h.18c1.18 0 2.28.75 2.88 1.82.38.65.32 1.48-.15 2.08H3.5c-.08-.52-.12-1.35-.05-1.3z"/><path fill="#8cc4ff" d="M10.75 6.9c1.12.14 2.12.85 2.68 1.75.18.32.14.78-.08 1.1H10.65c.02-.95.05-1.9.1-2.85z"/><path fill="#215a9a" d="M7 4.85h2.4c.18 0 .3.1.3.24 0 .78-.78 1.32-1.98 1.32-1.08 0-1.75-.5-1.92-1.2-.04-.14.06-.36.2-.36z"/><path fill="#fff" d="M3.4 10.55 14.4 10.4c.42.02.68.38.58.78-.1.42-.5.7-.95.72H4.1c-.58.02-.95-.3-.95-.75 0-.32.15-.55.25-.6z"/><path fill="#cfe6ff" d="M4.25 11.45h9.5v.42H4.4z"/>`,
  ),
  rebirth: svg(
    `<path fill="#ffb02e" d="M5.2 8.55 2.05 6.25.75 4.15.48 2.75 1.45 1.7 3.15 1.45 5.35 1.85 8 2.75 10.65 1.85 12.85 1.45 14.55 1.7 15.52 2.75 15.25 4.15 13.95 6.25 10.8 8.55 8 8.85 5.2 8.55Z"/><path fill="#ff7a1a" d="M5.65 8.35 3.05 6.55 1.95 4.85 1.72 3.65 2.45 2.95 3.85 2.75 5.65 3.05 8 3.65 10.35 3.05 12.15 2.75 13.55 2.95 14.28 3.65 14.05 4.85 12.95 6.55 10.35 8.35 8 8.55 5.65 8.35Z"/><path fill="#ffb02e" d="M6.45 8.7C4.75 9.45 4.15 11.75 4.75 14.05 5.85 12.05 6.35 10.15 6.45 8.7Z"/><path fill="#ff7a1a" d="M8 8.75C6.75 10.05 6.85 12.65 8.05 14.55 9.15 12.55 9.25 10.05 8 8.75Z"/><path fill="#ffb02e" d="M9.55 8.7C11.25 9.45 11.85 11.75 11.25 14.05 10.15 12.05 9.65 10.15 9.55 8.7Z"/><path fill="#ff7a1a" d="M7.55 5.85C6.82 6.28 6.78 7.18 7.55 7.58 8.32 7.18 8.28 6.28 7.55 5.85Z"/><path fill="#ffd08a" d="M1.45 1.7.62 1.05 1.35 1.85z"/><path fill="#ffd08a" d="M3.15 1.45 2.45.85 3.25 1.55z"/><path fill="#ffd08a" d="M5.35 1.85 4.85 1.15 5.65 1.95z"/><path fill="#ffd08a" d="M.48 2.75-.08 2.55.42 3.25z"/><path fill="#ffd08a" d="M14.55 1.7 15.38 1.05 14.65 1.85z"/><path fill="#ffd08a" d="M12.85 1.45 13.55.85 12.75 1.55z"/><path fill="#ffd08a" d="M10.65 1.85 11.15 1.15 10.35 1.95z"/><path fill="#ffd08a" d="M15.52 2.75 16.08 2.55 15.58 3.25z"/><path fill="#ffd08a" d="M4.75 14.05 4.42 14.75 5.25 14.15z"/><path fill="#ffd08a" d="M8.05 14.55 7.72 15.35 8.58 14.65z"/><path fill="#ffd08a" d="M11.25 14.05 11.58 14.75 10.75 14.15z"/><ellipse cx="10.35" cy="4.45" rx="1.12" ry=".9" fill="#ffb02e"/><circle cx="9.85" cy="4.3" r=".25" fill="#ff7a1a"/><path fill="#ff7a1a" d="M11.08 4.35 12.65 4.68 11.12 5.18z"/><path fill="#ffd08a" d="M9.48 3.68 9.12 2.55 9.92 3.58z"/><path fill="#ffd08a" d="M10.22 3.28 10 1.85 10.82 3.15z"/><path fill="#ffd08a" d="M10.98 3.62 11.55 2.35 11.88 3.72z"/>`,
  ),
  stun: svg(
    `<circle cx="8" cy="8" r="5.4" fill="none" stroke="#f0c14a" stroke-width="1.8"/><circle cx="8" cy="8" r="2.2" fill="none" stroke="#ffe08a" stroke-width="1.2"/>`,
  ),
  deathtouch: svg(
    `<circle cx="8" cy="8" r="2" fill="#3ecf5a"/><circle cx="8" cy="3.6" r="2.1" fill="#2eaa45"/><circle cx="12.1" cy="10.4" r="2.1" fill="#2eaa45"/><circle cx="3.9" cy="10.4" r="2.1" fill="#2eaa45"/><circle cx="8" cy="8" r="1.05" fill="#16381d"/>`,
  ),
  "double-attack": svg(
    `<path d="M3.2 2.2l1.2-.6 7.4 10.4-1.2.8z" fill="#b56bff"/><path d="M12.8 2.2l-1.2-.6-7.4 10.4 1.2.8z" fill="#9a4ef0"/><rect x="2.4" y="12.4" width="3.1" height="1.5" rx="0.4" transform="rotate(-35 3.9 13.1)" fill="#d7a6ff"/><rect x="10.5" y="12.4" width="3.1" height="1.5" rx="0.4" transform="rotate(35 12.1 13.1)" fill="#d7a6ff"/>`,
  ),
};

/** Field-only marks (not keywords). Bolt = ongoing trigger; skull = On Death. */
export const FIELD_EXTRA_ICONS: Record<string, string> = {
  ongoing: svg(
    `<polygon points="9.1,1.2 4.3,8.5 7.6,8.5 6.1,14.8 12.3,6.7 8.8,6.7" fill="#ffe447" stroke="#e6c200" stroke-width="0.35" stroke-linejoin="round"/>`,
  ),
  "on-death": svg(
    `<ellipse cx="8" cy="7.1" rx="4.5" ry="4.2" fill="#f4f4f4"/><rect x="5.2" y="10.4" width="5.6" height="2.8" rx="0.7" fill="#f4f4f4"/><circle cx="6.15" cy="7.2" r="1.2" fill="#1a1a1a"/><circle cx="9.85" cy="7.2" r="1.2" fill="#1a1a1a"/><path d="M7.15 9.15h1.7v1.45H7.15z" fill="#1a1a1a"/><path d="M5.7 12.3h.75v1.45H5.7zM7.62 12.3h.76v1.45H7.62zM9.55 12.3h.75v1.45H9.55z" fill="#1a1a1a"/>`,
  ),
};

const ATK_ICON = svg(
  `<path d="M8 1.1l1.15 5.2h1.35v1.35H9.15v4.6h1.45v1.35H5.4V12.25h1.45v-4.6H5.5V6.3h1.35L8 1.1z" fill="#c44bff"/><path d="M6.35 13.2h3.3v1.45H6.35z" fill="#a21caf"/>`,
);

const HP_ICON = svg(
  `<path d="M8 13.6s-5.3-3.3-5.3-6.6C2.7 5.2 4 3.8 5.7 3.8 6.8 3.8 7.6 4.5 8 5.4c.4-.9 1.2-1.6 2.3-1.6 1.7 0 3 1.4 3 3.2 0 3.3-5.3 6.6-5.3 6.6z" fill="#ff5a9a"/>`,
);

const FIXED_KEYWORDS = KEYWORDS.filter((k) => k !== "Snipe" && k !== "Move");

const KW_LINE_PART = /^(?:Double Attack|First Strike|Deathtouch|Defender|Trample|Rebirth|Shield|Stun|Move|Snipe \d+)$/;

const TRIGGER_RE = /On Reveal:|On Death:|On Kill:|Game Start:|Choose One:|On Reveal|On Death/g;
const HEAL_RE = /\b[Hh]eal \d+\b/g;
const MANA_GAIN_RE = /\+\d+ mana\b/g;
const COST_LESS_RE = /\bcosts? \d+ less\b/g;
const DAMAGE_RE = /\d+ damage\b/g;
const ANY_ALL_RE = /\b(?:ANY|ALL)\b/g;
const SNIPE_RE = /Snipe \d+/g;
const MOVE_RE = /\bMove\b/g;
const ATK_EMOJI_RE = /\u2694\uFE0F?/g;
const HP_EMOJI_RE = /\u2764\uFE0F?/g;
const STAT_BUFF_ATK_RE = /\+\d+\u2694\uFE0F?/g;
const STAT_BUFF_HP_RE = /\+\d+\u2764\uFE0F?/g;

type Hit = { start: number; end: number; html: string };

export type FormatCardTextOpts = {
  selfName?: string;
  cardNames: string[];
};

function isNameChar(ch: string): boolean {
  return /[A-Za-z0-9'\-]/.test(ch);
}

function isWholeWord(s: string, start: number, len: number): boolean {
  const left = start === 0 || !isNameChar(s[start - 1]!);
  const right = start + len >= s.length || !isNameChar(s[start + len]!);
  return left && right;
}

function findNeedle(hay: string, needle: string): number[] {
  if (!needle) return [];
  const out: number[] = [];
  let i = 0;
  while (i <= hay.length - needle.length) {
    const j = hay.indexOf(needle, i);
    if (j < 0) break;
    if (isWholeWord(hay, j, needle.length)) out.push(j);
    i = j + 1;
  }
  return out;
}

function eachRe(re: RegExp, s: string, fn: (m: RegExpExecArray) => void): void {
  const r = new RegExp(re.source, re.flags.includes("g") ? re.flags : `${re.flags}g`);
  let m: RegExpExecArray | null;
  while ((m = r.exec(s))) fn(m);
}

export function keywordSlug(label: string): string {
  return label.replace(/\s+\d+$/, "").toLowerCase().replace(/\s+/g, "-");
}

function wrapKeyword(label: string): string {
  const slug = keywordSlug(label);
  const icon = KEYWORD_ICONS[slug] ?? "";
  return `<span class="ct-kw ct-kw-${slug}">${icon}${esc(label)}</span>`;
}

function isKeywordOnlyLine(line: string): boolean {
  const parts = line.split(",").map((p) => p.trim()).filter(Boolean);
  return parts.length > 0 && parts.every((p) => KW_LINE_PART.test(p));
}

const ONGOING_LINE_START = /^(When|After|Before combat|At the start|On Kill)\b/;

/**
 * True when `text` has a triggered ability that keeps working while the unit
 * is in play. Skips keyword-only lines and one-shot On Reveal / On Death lines.
 */
export function hasOngoingTrigger(text: string): boolean {
  if (!text) return false;
  for (const raw of text.split(/\r?\n/)) {
    const line = raw.trim();
    if (!line) continue;
    if (isKeywordOnlyLine(line)) continue;
    if (/^On Reveal:/i.test(line) || /^On Death:/i.test(line)) continue;
    if (ONGOING_LINE_START.test(line)) return true;
    if (/\beach round\b/i.test(line) || /\bfor each\b/i.test(line)) return true;
  }
  return false;
}

/** Move is a keyword on a keyword-only line / comma list, or capitalised mid-sentence — not a leading verb. */
function isMoveKeyword(s: string, i: number): boolean {
  const lineStart = s.lastIndexOf("\n", i - 1) + 1;
  const nl = s.indexOf("\n", i);
  const line = s.slice(lineStart, nl < 0 ? s.length : nl);
  if (isKeywordOnlyLine(line)) return true;
  let j = i - 1;
  while (j >= 0 && s[j] === " ") j--;
  if (j < 0 || s[j] === "\n") return false;
  if (".!?".includes(s[j]!)) return false;
  if (s[j] === ":") return false;
  if (s[j] === ",") return true;
  return /[A-Za-z0-9]/.test(s[j]!);
}

function uniqueNames(names: string[]): string[] {
  const seen = new Set<string>();
  const out: string[] = [];
  for (const n of names) {
    if (!n || seen.has(n)) continue;
    seen.add(n);
    out.push(n);
  }
  out.sort((a, b) => b.length - a.length || a.localeCompare(b));
  return out;
}

function iconSpan(kind: "atk" | "hp"): string {
  const cls = kind === "atk" ? "ct-icon-atk" : "ct-icon-hp";
  const icon = kind === "atk" ? ATK_ICON : HP_ICON;
  return `<span class="${cls}">${icon}</span>`;
}

function applyHits(text: string, hits: Hit[]): string {
  hits.sort((a, b) => a.start - b.start || b.end - a.end);
  const chosen: Hit[] = [];
  let seenUntil = 0;
  for (const h of hits) {
    if (h.start < seenUntil || h.end <= h.start) continue;
    chosen.push(h);
    seenUntil = h.end;
  }
  let out = "";
  let pos = 0;
  for (const h of chosen) {
    out += esc(text.slice(pos, h.start));
    out += h.html;
    pos = h.end;
  }
  out += esc(text.slice(pos));
  return out.replace(/\n/g, "<br>");
}

export function formatCardText(text: string, opts: FormatCardTextOpts): string {
  if (!text) return "";
  const hits: Hit[] = [];
  const self = opts.selfName ?? "";

  for (const name of uniqueNames(opts.cardNames)) {
    for (const start of findNeedle(text, name)) {
      const end = start + name.length;
      if (name === self) {
        hits.push({ start, end, html: esc(name) });
      } else {
        hits.push({ start, end, html: `<span class="ct-name">${esc(name)}</span>` });
      }
    }
  }

  for (const kw of FIXED_KEYWORDS) {
    for (const start of findNeedle(text, kw)) {
      hits.push({ start, end: start + kw.length, html: wrapKeyword(kw) });
    }
  }
  eachRe(SNIPE_RE, text, (m) => {
    hits.push({ start: m.index, end: m.index + m[0].length, html: wrapKeyword(m[0]) });
  });
  eachRe(MOVE_RE, text, (m) => {
    if (!isMoveKeyword(text, m.index)) return;
    hits.push({ start: m.index, end: m.index + m[0].length, html: wrapKeyword(m[0]) });
  });

  eachRe(TRIGGER_RE, text, (m) => {
    hits.push({
      start: m.index,
      end: m.index + m[0].length,
      html: `<span class="ct-trigger">${esc(m[0])}</span>`,
    });
  });

  eachRe(HEAL_RE, text, (m) => {
    hits.push({
      start: m.index,
      end: m.index + m[0].length,
      html: `<span class="ct-heal">${esc(m[0])}</span>`,
    });
  });
  eachRe(MANA_GAIN_RE, text, (m) => {
    hits.push({
      start: m.index,
      end: m.index + m[0].length,
      html: `<span class="ct-mana">${esc(m[0])}</span>`,
    });
  });
  eachRe(COST_LESS_RE, text, (m) => {
    hits.push({
      start: m.index,
      end: m.index + m[0].length,
      html: `<span class="ct-mana">${esc(m[0])}</span>`,
    });
  });
  eachRe(DAMAGE_RE, text, (m) => {
    hits.push({
      start: m.index,
      end: m.index + m[0].length,
      html: `<span class="ct-dmg">${esc(m[0])}</span>`,
    });
  });
  eachRe(ANY_ALL_RE, text, (m) => {
    hits.push({
      start: m.index,
      end: m.index + m[0].length,
      html: `<span class="ct-any">${esc(m[0])}</span>`,
    });
  });

  eachRe(STAT_BUFF_ATK_RE, text, (m) => {
    const plusNum = m[0].replace(/\u2694\uFE0F?$/, "");
    hits.push({
      start: m.index,
      end: m.index + m[0].length,
      html: `<span class="ct-stat">${esc(plusNum)}${iconSpan("atk")}</span>`,
    });
  });
  eachRe(STAT_BUFF_HP_RE, text, (m) => {
    const plusNum = m[0].replace(/\u2764\uFE0F?$/, "");
    hits.push({
      start: m.index,
      end: m.index + m[0].length,
      html: `<span class="ct-stat">${esc(plusNum)}${iconSpan("hp")}</span>`,
    });
  });
  eachRe(ATK_EMOJI_RE, text, (m) => {
    hits.push({ start: m.index, end: m.index + m[0].length, html: iconSpan("atk") });
  });
  eachRe(HP_EMOJI_RE, text, (m) => {
    hits.push({ start: m.index, end: m.index + m[0].length, html: iconSpan("hp") });
  });

  return applyHits(text, hits);
}
