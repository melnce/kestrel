/** Missed wins: positions in which the seat to move can win this round.
 *  The wasm side owns positions and replies; this file owns the list, the
 *  banner and what the player has solved. */

import puzzlesUrl from "../../puzzles/puzzles.json?url";
import { Puzzles, type Game } from "../pkg/kestrel_wasm.js";
import { esc } from "./cardText.ts";
import { planRowHtml } from "./coach-panel.ts";
import type { Catalog, GameView, Plan } from "./types.ts";
import "./puzzles.css";

type Seat = 0 | 1;

export type PuzzleInfo = {
  id: string;
  group: string;
  title: string;
  seat: Seat;
  round: number;
  forced: boolean;
  target: number;
  replies: number;
  level: number;
  solutions: Plan[];
  played: Plan;
  playedWins: number;
};

type Progress = { solved: string[]; seen: string[]; tries: Record<string, number> };
type Verdict = { solved: boolean; beaten: number };

export type PuzzleHost = {
  catalog: () => Catalog;
  /** Show the list screen, with no game running. */
  showList: () => void;
  /** Drop the game on the table, if any. */
  leave: () => void;
  /** Start planning at this position. */
  start: (g: Game, seat: Seat) => void;
  /** Ready with this plan, as if the player had made it. */
  play: (plan: Plan) => void;
};

const KEY = "kestrel.puzzles";
/** The file keeps at most this many solutions per puzzle. */
const MAX_SOLUTIONS = 12;
const GROUPS: [string, string][] = [
  ["yours", "From your games"],
  ["stream", "From streams"],
  ["bots", "From bot games"],
];
const LEVELS = ["Easy", "Medium", "Hard"];

let host: PuzzleHost;
let set: Puzzles | null = null;
let list: PuzzleInfo[] = [];
let current: PuzzleInfo | null = null;
let view: GameView | null = null;
let verdict: Verdict | null = null;
let shown = false;
/** Puzzles whose solution was opened on this page; playing it back is not solving it. */
const peeked = new Set<string>();

const $ = (id: string): HTMLElement => {
  const el = document.getElementById(id);
  if (!el) throw new Error(`#${id} missing`);
  return el;
};

const strings = (v: unknown): string[] =>
  Array.isArray(v) ? v.filter((x): x is string => typeof x === "string") : [];

function loadProgress(): Progress {
  try {
    const raw = JSON.parse(localStorage.getItem(KEY) ?? "{}") as Partial<Progress> | null;
    const tries = raw?.tries;
    return {
      solved: strings(raw?.solved),
      seen: strings(raw?.seen),
      tries: tries && typeof tries === "object" && !Array.isArray(tries) ? tries : {},
    };
  } catch {
    return { solved: [], seen: [], tries: {} };
  }
}

function updateProgress(change: (p: Progress) => void): void {
  const p = loadProgress();
  change(p);
  try {
    localStorage.setItem(KEY, JSON.stringify(p));
  } catch {
    /* quota */
  }
}

async function load(): Promise<Puzzles> {
  if (set) return set;
  const res = await fetch(puzzlesUrl);
  if (!res.ok) throw new Error(`HTTP ${res.status}`);
  set = new Puzzles(await res.text());
  list = JSON.parse(set.list()) as PuzzleInfo[];
  return set;
}

function levelHtml(level: number): string {
  const name = LEVELS[level - 1] ?? "Hard";
  const dots = LEVELS.map((_, i) => `<i class="${i < level ? "on" : ""}"></i>`).join("");
  return `<span class="puzzle-level" role="img" aria-label="${name}" title="${name}">${dots}</span>`;
}

function rowHtml(p: PuzzleInfo, progress: Progress): string {
  const solved = progress.solved.includes(p.id);
  const state = solved
    ? `<span class="puzzle-solved">✓ Solved</span>`
    : progress.seen.includes(p.id)
      ? `<span class="puzzle-state">Solution seen</span>`
      : progress.tries[p.id]
        ? `<span class="puzzle-state">Tried</span>`
        : "";
  return `<li><button type="button" class="puzzle-row" data-puzzle="${esc(p.id)}">
    <span class="puzzle-title">${esc(p.title)}</span>
    <span class="puzzle-kind">${p.forced ? "Certain win" : "Best chance"}</span>
    ${levelHtml(p.level)}
    ${state}
  </button></li>`;
}

function nextUnsolved(after: string | null): PuzzleInfo | null {
  const { solved } = loadProgress();
  const start = list.findIndex((p) => p.id === after) + 1;
  const order = [...list.slice(start), ...list.slice(0, start)];
  return order.find((p) => p.id !== after && !solved.includes(p.id)) ?? null;
}

function renderList(): void {
  const progress = loadProgress();
  const solved = list.filter((p) => progress.solved.includes(p.id)).length;
  $("puzzleCount").textContent = `Solved ${solved} of ${list.length}`;
  $("puzzleNextBtn").hidden = !nextUnsolved(null);
  $("puzzleList").innerHTML = GROUPS.map(([group, heading]) => {
    const rows = list.filter((p) => p.group === group);
    if (!rows.length) return "";
    return `<section data-group="${group}"><h2>${heading}</h2><ul class="puzzle-rows">${rows
      .map((p) => rowHtml(p, progress))
      .join("")}</ul></section>`;
  }).join("");
}

export async function openPuzzleList(): Promise<void> {
  host.showList();
  $("puzzleCount").textContent = set ? "" : "Loading…";
  try {
    await load();
    renderList();
  } catch (e) {
    $("puzzleCount").textContent = `Could not load the positions (${e instanceof Error ? e.message : String(e)}).`;
  }
}

function openPuzzle(id: string): void {
  const p = list.find((x) => x.id === id);
  if (!set || !p) return;
  const g = set.game(id);
  view = JSON.parse(g.view(p.seat)) as GameView;
  host.leave();
  current = p;
  host.start(g, p.seat);
  renderBanner();
}

export function puzzleActive(): boolean {
  return current != null;
}

/** Leave puzzle mode. */
export function endPuzzle(): void {
  current = null;
  verdict = null;
  shown = false;
  $("puzzleBanner").hidden = true;
  $("puzzleSolution").hidden = true;
  $("puzzleSolution").replaceChildren();
}

/** Judge a plan, and pick the opponent reply that shows why. */
export function answerPuzzle(plan: Plan): { game: Game; reply: Plan } | null {
  if (!set || !current) return null;
  const { id, forced } = current;
  const { solved, wins } = JSON.parse(set.check(id, JSON.stringify(plan))) as { solved: boolean; wins: boolean[] };
  verdict = { solved, beaten: wins.filter(Boolean).length };
  shown = false;
  updateProgress((p) => {
    p.tries[id] = (Number(p.tries[id]) || 0) + 1;
    if (solved && !peeked.has(id) && !p.solved.includes(id)) p.solved.push(id);
  });
  const example = wins.indexOf(solved && !forced);
  const i = Math.max(0, example);
  return { game: set.replyGame(id, i), reply: JSON.parse(set.replyPlan(id, i)) as Plan };
}

/** The round has been played out in full: the answer may now be judged aloud. */
export function showPuzzleVerdict(): void {
  if (!current || !verdict || shown) return;
  shown = true;
  renderBanner();
}

function verdictText(p: PuzzleInfo, v: Verdict): string {
  if (p.forced) {
    return v.solved ? "Solved. This wins against every reply." : "Not a certain win. Here the opponent has an answer.";
  }
  const count = `This wins against ${v.beaten} of ${p.replies} replies.`;
  return v.solved ? `Solved. ${count}` : `${count} There is a better play.`;
}

function renderBanner(): void {
  const p = current;
  if (!p) return;
  const el = $("puzzleBanner");
  const v = shown ? verdict : null;
  const goal = p.forced
    ? "Find the play that wins this round whatever the opponent does."
    : "No play wins for certain here. Find the one with the best chance to win this round.";
  const next = v ? nextUnsolved(p.id) : null;
  el.innerHTML = `<p class="puzzle-copy" role="status">
      <strong>${esc(p.title)}</strong>
      <span class="${v ? (v.solved ? "puzzle-ok" : "puzzle-bad") : ""}">${esc(v ? verdictText(p, v) : goal)}</span>
    </p>
    <div class="puzzle-actions">
      ${v ? `<button type="button" data-act="retry">Try again</button>` : ""}
      ${next ? `<button type="button" data-act="next" class="${v?.solved ? "primary" : ""}">Next puzzle</button>` : ""}
      <button type="button" data-act="solution">${$("puzzleSolution").hidden ? "Show solution" : "Hide solution"}</button>
      <button type="button" data-act="list">All puzzles</button>
    </div>`;
  el.hidden = false;
}

function solutionHtml(p: PuzzleInfo): string {
  const cat = host.catalog();
  const row = (label: string, plan: Plan): string => planRowHtml(label, plan, [], {}, view, cat, p.seat, "the opponent's");
  const best = p.solutions[0]!;
  const beats = (n: number): string => (p.forced ? "" : `, wins against ${n} of ${p.replies}`);
  const more = p.solutions.length - 1;
  const others =
    p.forced && more > 0
      ? `<p class="puzzle-others">${p.solutions.length >= MAX_SOLUTIONS ? `At least ${more}` : more} other ${more === 1 ? "play also wins" : "plays also win"}.</p>`
      : "";
  const won = (JSON.parse(set!.check(p.id, JSON.stringify(best))) as { wins: boolean[] }).wins.filter(Boolean).length;
  return `${row(`Best play${beats(won)}`, best)}
    ${others}
    ${row(`Played in the game${beats(p.playedWins)}`, p.played)}
    <button type="button" data-act="watch">Watch the best play</button>`;
}

function toggleSolution(): void {
  const p = current;
  if (!p) return;
  const el = $("puzzleSolution");
  el.hidden = !el.hidden;
  if (!el.hidden) {
    if (!loadProgress().solved.includes(p.id)) {
      peeked.add(p.id);
      updateProgress((g) => {
        if (!g.seen.includes(p.id)) g.seen.push(p.id);
      });
    }
    el.innerHTML = solutionHtml(p);
  }
  renderBanner();
}

export function initPuzzles(h: PuzzleHost): void {
  host = h;
  $("puzzlesBtn").addEventListener("click", () => void openPuzzleList());
  $("puzzleNextBtn").addEventListener("click", () => {
    const p = nextUnsolved(null);
    if (p) openPuzzle(p.id);
  });
  $("puzzleList").addEventListener("click", (ev) => {
    const id = (ev.target as HTMLElement).closest<HTMLElement>("[data-puzzle]")?.dataset.puzzle;
    if (id) openPuzzle(id);
  });
  $("puzzleBanner").addEventListener("click", (ev) => {
    const act = (ev.target as HTMLElement).closest<HTMLElement>("[data-act]")?.dataset.act;
    if (!current || !act) return;
    if (act === "retry") openPuzzle(current.id);
    else if (act === "solution") toggleSolution();
    else if (act === "list") void openPuzzleList();
    else if (act === "next") {
      const p = nextUnsolved(current.id);
      if (p) openPuzzle(p.id);
    }
  });
  $("puzzleSolution").addEventListener("click", (ev) => {
    if (!current || !(ev.target as HTMLElement).closest("[data-act='watch']")) return;
    const best = current.solutions[0]!;
    openPuzzle(current.id);
    host.play(best);
  });
}
