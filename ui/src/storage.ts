import type { GameView, RecordJson } from "./types.ts";

const KEY = "kestrel.recentGames";
const MAX = 20;

/** What the start screen shows about a finished game. Missing on older saves. */
export type RecentInfo = {
  mode: string;
  round: number;
  legendaries: [string, string];
  outcome: GameView["outcome"];
  human: number | null;
};

export type RecentGame = {
  id: string;
  at: number;
  title: string;
  record: RecordJson;
  info?: RecentInfo;
};

export function loadRecent(): RecentGame[] {
  try {
    const raw = localStorage.getItem(KEY);
    if (!raw) return [];
    const parsed = JSON.parse(raw) as RecentGame[];
    return Array.isArray(parsed) ? parsed.slice(0, MAX) : [];
  } catch {
    return [];
  }
}

export function saveRecent(rec: RecordJson, title: string, info?: RecentInfo): void {
  const list = loadRecent();
  list.unshift({
    id: `${Date.now()}-${Math.random().toString(36).slice(2, 8)}`,
    at: Date.now(),
    title,
    record: rec,
    info,
  });
  try {
    localStorage.setItem(KEY, JSON.stringify(list.slice(0, MAX)));
  } catch {
    /* quota */
  }
}

export function downloadJson(filename: string, text: string): void {
  const blob = new Blob([text], { type: "application/json" });
  const url = URL.createObjectURL(blob);
  const a = document.createElement("a");
  a.href = url;
  a.download = filename;
  a.textContent = "Download";
  document.body.appendChild(a);
  a.click();
  a.remove();
  URL.revokeObjectURL(url);
}
