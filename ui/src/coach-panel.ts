import { Game } from "../pkg/kestrel_wasm.js";
import { alignmentForId } from "./alignment.ts";
import { artImgHtml } from "./art.ts";
import {
  Coach,
  type CoachFinding,
  type CoachGrade,
  type CoachLimits,
  type CoachReport,
  type CoachTurn,
  type CoachVerdict,
} from "./coach.ts";
import { laneName, placeName } from "./places.ts";
import { esc } from "./render.ts";
import type { Catalog, CatalogCard, GameView, Mode, Plan, Play, Target, UnitView } from "./types.ts";
import { handCards } from "./types.ts";

export const COACH_STORAGE_KEY = "kestrel.coachAfterGame";
export const COACH_MAX_FINDINGS = 5;
const FOOTNOTE =
  "Win chances come from the bot playing both sides from your position, using only what you could see. There may be better plays the bot didn't think of.";

const WEBDRIVER_LIMITS: CoachLimits = {
  candidateRuns: 1,
  screenBatch: 4,
  screenMax: 4,
  confirmSamples: 4,
  chunk: 4,
  horizonScreen: 0,
  horizonConfirm: 0,
};

type SnapUnit = { uid?: number; card?: number };
type SnapHand = { uid?: number; card?: number };
type Snap = {
  cards?: string[];
  state?: {
    board?: ((SnapUnit | null)[] | null)[][] | null;
    players?: { hand?: SnapHand[] }[];
  };
};

export type CoachPanelHost = {
  openHistory: (opts?: { at?: "start" | "end"; round?: number }) => void;
  playFromRound: (round: number) => void;
  backToReview: () => void;
  catalog: () => Catalog;
  humanSeat: () => 0 | 1 | null;
  inRetry: () => boolean;
};

type CoachWindow = Window & {
  __kestrelCoachLimits?: CoachLimits;
  __kestrelCoachWorkers?: number;
};

let host: CoachPanelHost | null = null;
let coach: Coach | null = null;
let gen = 0;
let seat: 0 | 1 = 0;
let deckInfo: "open" | "closed" = "closed";
let fedTurns: CoachTurn[] = [];
let lastReport: CoachReport | null = null;
let overlay: CoachReport | null = null;
let finished = false;
let enabledThisGame = false;
let modeThisGame: Mode | null = null;
const viewCache = new Map<string, GameView | null>();
type GradeEntry = { status: "checking" } | { status: "done"; grade: CoachGrade };
const grades = new Map<number, GradeEntry>();
let gradeToken = 0;
let gradeFinding: CoachFinding | null = null;
let gradeCardOpen = false;

function $panel(): HTMLElement {
  const el = document.getElementById("coachPanel");
  if (!el) throw new Error("#coachPanel missing");
  return el;
}

export function coachPref(): boolean {
  try {
    const v = localStorage.getItem(COACH_STORAGE_KEY);
    if (v == null) return true;
    return v !== "0" && v !== "false";
  } catch {
    return true;
  }
}

export function setCoachPref(on: boolean): void {
  try {
    localStorage.setItem(COACH_STORAGE_KEY, on ? "1" : "0");
  } catch {
    /* quota / private mode */
  }
}

export function syncCoachToggle(): void {
  const el = document.getElementById("coachToggle") as HTMLInputElement | null;
  if (el) el.checked = coachPref();
}

function hookLimits(): { limits?: CoachLimits; workers?: number } {
  const w = window as CoachWindow;
  const limits = w.__kestrelCoachLimits ?? (navigator.webdriver ? WEBDRIVER_LIMITS : undefined);
  const workers = w.__kestrelCoachWorkers ?? (navigator.webdriver ? 2 : undefined);
  return { limits, workers };
}

function sortFindings(findings: CoachFinding[]): CoachFinding[] {
  return [...findings].sort((a, b) => {
    if (a.kind !== b.kind) return a.kind === "missed-win" ? -1 : 1;
    const da = a.betterWin - a.playedWin;
    const db = b.betterWin - b.playedWin;
    if (db !== da) return db - da;
    return a.round - b.round;
  });
}

function displayedReport(): CoachReport | null {
  if (overlay) {
    const findings = sortFindings(overlay.findings);
    return { ...overlay, findings };
  }
  return lastReport;
}

function attachCoach(c: Coach, myGen: number): void {
  c.onUpdate = (r) => {
    if (myGen !== gen) return;
    lastReport = r;
    if (overlay) return;
    if (finished && panelShouldShow()) render(r);
  };
}

function createCoach(): Coach {
  const { limits, workers } = hookLimits();
  const c = new Coach({ seat, deckInfo, workers, limits });
  attachCoach(c, gen);
  return c;
}

function killCoach(): void {
  gen += 1;
  if (coach) {
    coach.onUpdate = null;
    coach.dispose();
  }
  coach = null;
  viewCache.clear();
}

function hidePanel(): void {
  const el = $panel();
  el.hidden = true;
  el.innerHTML = "";
}

function panelShouldShow(): boolean {
  if (host?.inRetry()) return false;
  const outcome = document.getElementById("outcomeScreen");
  if (!outcome || outcome.hidden) return false;
  if (modeThisGame !== "vs-bot") return false;
  if (!enabledThisGame) return false;
  return true;
}

function parseSnap(snapshot: string): Snap | null {
  try {
    return JSON.parse(snapshot) as Snap;
  } catch {
    return null;
  }
}

function viewFromSnapshot(snapshot: string): GameView | null {
  if (!snapshot) return null;
  if (viewCache.has(snapshot)) return viewCache.get(snapshot) ?? null;
  let view: GameView | null = null;
  try {
    const g = Game.fromSnapshot(snapshot);
    try {
      view = JSON.parse(g.view(-1)) as GameView;
    } finally {
      g.free();
    }
  } catch {
    view = null;
  }
  viewCache.set(snapshot, view);
  return view;
}

function catalogCard(id: string, cat: Catalog): CatalogCard | undefined {
  return cat.cards.find((c) => c.id === id);
}

function idFromIndex(snap: Snap, index: number): string {
  return snap.cards?.[index] ?? "";
}

function findUid(snap: Snap, uid: number, view: GameView | null): { id: string; name?: string; text?: string; kind?: string } | null {
  if (view) {
    for (const p of view.players) {
      for (const c of handCards(p.hand)) {
        if (c.uid === uid) return { id: c.id, name: c.name, text: c.text, kind: c.kind };
      }
    }
    for (const side of view.board) {
      for (const lane of side) {
        for (const u of lane) {
          if (u && u.uid === uid) return { id: u.id, name: u.name, text: u.text, kind: "unit" };
        }
      }
    }
  }
  for (const p of snap.state?.players ?? []) {
    for (const h of p.hand ?? []) {
      if (h.uid === uid) return { id: idFromIndex(snap, h.card ?? -1) };
    }
  }
  for (const side of snap.state?.board ?? []) {
    for (const lane of side ?? []) {
      for (const u of lane ?? []) {
        if (u && u.uid === uid) return { id: idFromIndex(snap, u.card ?? -1) };
      }
    }
  }
  return null;
}

function unitAt(snap: Snap, view: GameView | null, p: number, l: number, s: number): { id: string; name?: string } | null {
  const fromView: UnitView | null | undefined = view?.board[p]?.[l]?.[s];
  if (fromView) return { id: fromView.id, name: fromView.name };
  const u = snap.state?.board?.[p]?.[l]?.[s];
  if (!u) return null;
  return { id: idFromIndex(snap, u.card ?? -1) };
}

function cardName(id: string, cat: Catalog, fallback: string, explicit?: string): string {
  if (explicit) return explicit;
  if (!id) return fallback;
  return catalogCard(id, cat)?.name ?? id;
}

function describeTarget(
  t: Target,
  snap: Snap,
  view: GameView | null,
  cat: Catalog,
  human: 0 | 1,
  rival: string,
): string {
  if (t.t === "space") return `at ${placeName(t.l, t.s)}`;
  if (t.t === "barrier") {
    const whose = t.p === human ? "your" : rival;
    return `on ${whose} ${laneName(t.l)} barrier`;
  }
  const u = unitAt(snap, view, t.p, t.l, t.s);
  const name = u ? cardName(u.id, cat, "a character", u.name) : "a character";
  return `on ${name}, ${placeName(t.l, t.s)}`;
}

function findUidPlace(snap: Snap, view: GameView | null, uid: number): { l: number; s: number } | null {
  if (view) {
    for (const side of view.board) {
      for (let l = 0; l < side.length; l++) {
        const lane = side[l];
        if (!lane) continue;
        for (let s = 0; s < lane.length; s++) {
          if (lane[s]?.uid === uid) return { l, s };
        }
      }
    }
  }
  for (const side of snap.state?.board ?? []) {
    for (let l = 0; l < (side ?? []).length; l++) {
      const lane = side?.[l];
      for (let s = 0; s < (lane ?? []).length; s++) {
        if (lane?.[s]?.uid === uid) return { l, s };
      }
    }
  }
  return null;
}

/** Start-of-turn place, then any earlier play or move of this character in the same plan. */
function lastKnownPlace(
  uid: number,
  prior: Play[],
  snap: Snap,
  view: GameView | null,
): { l: number; s: number } | null {
  let place = findUidPlace(snap, view, uid);
  for (const prev of prior) {
    if (prev.play === "unit" && prev.hand === uid) place = { l: prev.l, s: prev.s };
    else if (prev.play === "move" && prev.unit === uid) place = { l: prev.l, s: prev.s };
  }
  return place;
}

function playCaption(
  p: Play,
  prior: Play[],
  snap: Snap,
  view: GameView | null,
  cat: Catalog,
  human: 0 | 1,
  rival: string,
): { verb: "Played" | "Moved" | "Cast"; rest: string } {
  const named = (t: Target): string => describeTarget(t, snap, view, cat, human, rival);
  if (p.play === "unit") {
    let rest = `to ${placeName(p.l, p.s)}`;
    if (p.targets.length) rest += `, ${p.targets.map(named).join("; ")}`;
    return { verb: "Played", rest };
  }
  if (p.play === "move") {
    const from = lastKnownPlace(p.unit, prior, snap, view);
    const to = placeName(p.l, p.s);
    return { verb: "Moved", rest: from ? `from ${placeName(from.l, from.s)} to ${to}` : `to ${to}` };
  }
  if (!p.targets.length) return { verb: "Cast", rest: "" };
  return { verb: "Cast", rest: p.targets.map(named).join("; ") };
}

function playUid(p: Play): number | null {
  if (p.play === "unit" || p.play === "spell") return p.hand;
  if (p.play === "move") return p.unit;
  return null;
}

function playKey(p: Play): string {
  return JSON.stringify(p);
}

function pct(n: number): number {
  return Math.round(n * 100);
}

function miniCardHtml(
  p: Play,
  snap: Snap,
  view: GameView | null,
  cat: Catalog,
  human: 0 | 1,
  dimmed: boolean,
  rival: string,
  prior: Play[],
): string {
  const uid = playUid(p);
  const found = uid != null ? findUid(snap, uid, view) : null;
  const id = found?.id ?? "";
  const card = id ? catalogCard(id, cat) : undefined;
  const name = found?.name ?? card?.name ?? (id || (uid != null ? `#${uid}` : "card"));
  const { verb, rest } = playCaption(p, prior, snap, view, cat, human, rival);
  const verbClass = verb === "Moved" ? "moved" : verb === "Cast" ? "cast" : "played";
  const dest = `<span class="coach-play-dest"><span class="coach-play-verb ${verbClass}">${esc(verb)}</span>${rest ? ` ${esc(rest)}` : ""}</span>`;
  const art = artImgHtml(id, "coach-art");
  const hasArt = art ? "has-art" : "";
  const kind = found?.kind ?? card?.kind ?? "";
  const align = alignmentForId(id, card?.alignment);
  const text = found?.text ?? card?.text ?? "";
  const tipStats = card ? `Cost ${card.cost}` : "";
  return `<div class="coach-play ${dimmed ? "dimmed" : ""} ${hasArt}" data-card-name="${esc(name)}" data-card-id="${esc(id)}" data-kind="${esc(kind)}" data-alignment="${esc(align)}" data-text="${esc(text)}" data-tip-stats="${esc(tipStats)}">
    <span class="coach-thumb">${art || `<span class="coach-thumb-fallback" aria-hidden="true"></span>`}</span>
    <span class="coach-play-copy">
      <span class="coach-play-name">${esc(name)}</span>
      ${dest}
    </span>
  </div>`;
}

/** One plan as a row of small cards. Plays also in `other` are dimmed. */
export function planRowHtml(
  label: string,
  plan: Plan,
  other: Plan,
  snap: Snap,
  view: GameView | null,
  cat: Catalog,
  human: 0 | 1,
  rival = "the bot's",
): string {
  if (!plan.length) {
    return `<div class="coach-plan"><span class="coach-plan-label">${esc(label)}</span> <span class="coach-nothing">nothing</span></div>`;
  }
  const otherKeys = new Set(other.map(playKey));
  const cards = plan
    .map((p, i) => miniCardHtml(p, snap, view, cat, human, otherKeys.has(playKey(p)), rival, plan.slice(0, i)))
    .join("");
  return `<div class="coach-plan"><span class="coach-plan-label">${esc(label)}</span><div class="coach-play-row">${cards}</div></div>`;
}

function gradeBadgeText(g: CoachGrade): string {
  const p = pct(g.win);
  switch (g.verdict) {
    case "right":
      return `Retry: right move, ${p}%`;
    case "best":
      return `Retry: even better, ${p}%`;
    case "improved":
      return `Retry: better than before, ${p}%`;
    case "costly":
      return `Retry: still costly, ${p}%`;
    case "missed-again":
      return `Retry: missed the win again, ${p}%`;
  }
}

function gradeBadgeHtml(round: number): string {
  const e = grades.get(round);
  if (!e) return "";
  if (e.status === "checking") return `<span class="coach-retry-badge">Retry: checking…</span>`;
  return `<span class="coach-retry-badge">${esc(gradeBadgeText(e.grade))}</span>`;
}

function paintFindingBadges(): void {
  if (!panelShouldShow()) return;
  const report = displayedReport();
  if (!report) return;
  const el = $panel();
  const outcome = document.getElementById("outcomeScreen");
  const scrollPanel = el.scrollTop;
  const scrollOutcome = outcome?.scrollTop ?? 0;
  const findingsEl = el.querySelector(".coach-findings");
  if (!findingsEl) {
    render(report);
    el.scrollTop = scrollPanel;
    if (outcome) outcome.scrollTop = scrollOutcome;
    return;
  }
  const cat = host?.catalog() ?? { cards: [], locations: [], decks: [], unsupported: [], version: "" };
  const human = host?.humanSeat() ?? seat;
  const findings = sortFindings(report.findings).slice(0, COACH_MAX_FINDINGS);
  findingsEl.innerHTML = findings.map((f) => findingHtml(f, cat, human ?? 0)).join("");
  el.scrollTop = scrollPanel;
  if (outcome) outcome.scrollTop = scrollOutcome;
}

function findingHtml(f: CoachFinding, cat: Catalog, human: 0 | 1): string {
  const snap = parseSnap(f.snapshot) ?? {};
  const view = f.snapshot ? viewFromSnapshot(f.snapshot) : null;
  const a = pct(f.playedWin);
  const b = pct(f.betterWin);
  const drop = a - b;
  const title =
    f.kind === "missed-win" ? `Round ${f.round}: you missed a win` : `Round ${f.round}: ${a}% → ${b}%`;
  const meta =
    f.kind === "missed-win"
      ? ""
      : `<span class="coach-win-label">win chance</span> <span class="coach-drop">${drop > 0 ? "+" : ""}${drop}</span>`;
  const badge = gradeBadgeHtml(f.round);
  return `<article class="coach-finding" data-round="${f.round}" data-kind="${f.kind}">
    <header class="coach-finding-head">
      <h3 class="coach-finding-title">${esc(title)}</h3>
      ${meta}
      ${badge}
    </header>
    ${planRowHtml("You played", f.played, f.better, snap, view, cat, human)}
    ${planRowHtml("Better", f.better, f.played, snap, view, cat, human)}
    <div class="coach-finding-actions">
      <button type="button" class="coach-show-turn" data-round="${f.round}">Show turn</button>
      <button type="button" class="coach-play-again" data-round="${f.round}">Try again</button>
    </div>
  </article>`;
}

function render(report: CoachReport): void {
  const el = $panel();
  if (!panelShouldShow()) {
    hidePanel();
    return;
  }
  const cat = host?.catalog() ?? { cards: [], locations: [], decks: [], unsupported: [], version: "" };
  const human = host?.humanSeat() ?? seat;
  const findings = sortFindings(report.findings).slice(0, COACH_MAX_FINDINGS);
  const progress = report.done
    ? `<div class="coach-status"><span class="coach-count">Checked ${report.checked} of ${report.total}</span> <span class="coach-done">done</span></div>`
    : `<div class="coach-status">
        <div class="coach-progress-track" aria-hidden="true"><span class="coach-progress-fill" style="width:${report.total ? Math.round((100 * report.checked) / report.total) : 0}%"></span></div>
        <span class="coach-count">Checking your turns: ${report.checked} of ${report.total}</span>
      </div>`;
  let body = "";
  if (report.done && findings.length === 0) {
    body = `<p class="coach-empty">No costly turns found in ${report.total} rounds.</p>`;
  } else if (findings.length) {
    body = `<div class="coach-findings">${findings.map((f) => findingHtml(f, cat, human ?? 0)).join("")}</div>`;
  }
  el.innerHTML = `<h2>Your costly turns</h2>${progress}${body}<p class="coach-footnote">${esc(FOOTNOTE)}</p>`;
  el.hidden = false;
  el.dataset.coachState = report.done ? "done" : "running";
}

function $grade(): HTMLElement {
  const el = document.getElementById("coachGrade");
  if (!el) throw new Error("#coachGrade missing");
  return el;
}

function verdictTitle(v: CoachVerdict, kind: CoachFinding["kind"]): string {
  if (kind === "missed-win" && v === "right") return "Right move: that wins on the spot";
  if (v === "missed-again") return "You missed the win again";
  if (v === "best") return "Even better than the coach's play";
  if (v === "right") return "Right move";
  if (v === "improved") return "Better than before, but there is a stronger play";
  if (v === "costly") return "Still a costly move";
  return "";
}

function verdictTone(v: CoachVerdict | "checking" | "error"): string {
  if (v === "right" || v === "best") return "ok";
  if (v === "improved") return "warn";
  if (v === "checking") return "checking";
  return "bad";
}

export function mountCoachGrade(where: "panel" | "outcome"): void {
  const el = document.getElementById("coachGrade");
  if (!el) return;
  const parent =
    where === "outcome"
      ? document.getElementById("outcomeGradeSlot")
      : document.getElementById("planMain");
  if (!parent) return;
  if (el.parentElement !== parent) parent.insertBefore(el, parent.firstChild);
}

function closeGradeCard(): void {
  gradeCardOpen = false;
  const el = document.getElementById("coachGrade");
  if (!el) return;
  el.hidden = true;
  el.removeAttribute("data-verdict");
  el.removeAttribute("data-attempt");
  el.removeAttribute("data-round");
  el.innerHTML = "";
  mountCoachGrade("panel");
}

export function hideCoachGrade(): void {
  closeGradeCard();
}

function paintGrade(opts: {
  attempt: number;
  round: number;
  verdict: CoachVerdict | "checking" | "error";
  body: string;
}): void {
  const el = $grade();
  el.hidden = false;
  el.dataset.attempt = String(opts.attempt);
  el.dataset.round = String(opts.round);
  el.dataset.verdict = opts.verdict;
  el.className = `coach-grade coach-grade-${verdictTone(opts.verdict)}`;
  el.innerHTML = opts.body;
}

export function beginRetryGrade(finding: CoachFinding, plan: Plan, attempt: number): void {
  if (gradeFinding && gradeFinding.round !== finding.round) {
    const prev = grades.get(gradeFinding.round);
    if (prev?.status === "checking") grades.delete(gradeFinding.round);
  }
  coach?.cancelGrade();
  gradeToken = attempt;
  gradeFinding = finding;
  gradeCardOpen = true;
  grades.set(finding.round, { status: "checking" });
  mountCoachGrade("panel");
  const total = finding.samples > 0 ? finding.samples : 1;
  paintGrade({
    attempt,
    round: finding.round,
    verdict: "checking",
    body: `<div class="coach-grade-copy">
      <p class="coach-grade-title">Checking your move…</p>
      <div class="coach-progress-track" aria-hidden="true"><span class="coach-progress-fill" id="coachGradeFill" style="width:0%"></span></div>
      <p class="coach-grade-progress">0 of ${total}</p>
      <div class="coach-grade-actions">
        <button type="button" id="coachGradeBack">Back to my costly turns</button>
        <button type="button" id="coachGradeDismiss" aria-label="Dismiss">Dismiss</button>
      </div>
    </div>`,
  });
  const c = coach;
  if (!c) {
    grades.delete(finding.round);
    showGradeError(finding.round, attempt);
    return;
  }
  void c
    .grade(finding, plan, (done, n) => {
      if (gradeToken !== attempt || !gradeCardOpen) return;
      const fill = document.getElementById("coachGradeFill");
      if (fill) fill.style.width = `${n ? Math.round((100 * done) / n) : 0}%`;
      const prog = document.querySelector("#coachGrade .coach-grade-progress");
      if (prog) prog.textContent = `${done} of ${n}`;
    })
    .then((g) => {
      if (gradeToken !== attempt) return;
      grades.set(finding.round, { status: "done", grade: g });
      if (gradeCardOpen) showGradeResult(finding, g, attempt);
      else paintFindingBadges();
    })
    .catch((e: unknown) => {
      const aborted = e instanceof Error && e.name === "AbortError";
      if (aborted) return;
      if (gradeToken !== attempt) return;
      grades.delete(finding.round);
      if (gradeCardOpen) showGradeError(finding.round, attempt);
      else paintFindingBadges();
    });
}

function showGradeError(round: number, attempt: number): void {
  paintGrade({
    attempt,
    round,
    verdict: "error",
    body: `<div class="coach-grade-copy">
      <p class="coach-grade-title">Couldn't check this move.</p>
      <div class="coach-grade-actions">
        <button type="button" id="coachGradeRetry" data-round="${round}">Try again</button>
        <button type="button" id="coachGradeBack">Back to my costly turns</button>
        <button type="button" id="coachGradeDismiss" aria-label="Dismiss">Dismiss</button>
      </div>
    </div>`,
  });
}

function showGradeResult(finding: CoachFinding, g: CoachGrade, attempt: number): void {
  const hideBetter = g.verdict === "improved" || g.verdict === "costly" || g.verdict === "missed-again";
  const line = `Win chance ${pct(g.win)}%. First time ${pct(g.playedWin)}%, coach's play ${pct(g.betterWin)}%.`;
  const betterBtn = hideBetter
    ? `<button type="button" id="coachGradeShowBetter">Show the better play</button>`
    : "";
  paintGrade({
    attempt,
    round: finding.round,
    verdict: g.verdict,
    body: `<div class="coach-grade-copy">
      <p class="coach-grade-title">${esc(verdictTitle(g.verdict, finding.kind))}</p>
      <p class="coach-grade-line">${esc(line)}</p>
      <div class="coach-grade-actions">
        <button type="button" id="coachGradeRetry" data-round="${finding.round}">Try again</button>
        <button type="button" id="coachGradeBack">Back to my costly turns</button>
        ${betterBtn}
        <button type="button" id="coachGradeDismiss" aria-label="Dismiss">Dismiss</button>
      </div>
      <div id="coachGradeBetter" hidden></div>
    </div>`,
  });
}

function revealBetterPlay(): void {
  const slot = document.getElementById("coachGradeBetter");
  const f = gradeFinding;
  if (!slot || !f) return;
  const cat = host?.catalog() ?? { cards: [], locations: [], decks: [], unsupported: [], version: "" };
  const human = host?.humanSeat() ?? seat;
  const snap = parseSnap(f.snapshot) ?? {};
  const view = f.snapshot ? viewFromSnapshot(f.snapshot) : null;
  slot.innerHTML = planRowHtml("Better", f.better, f.played, snap, view, cat, human ?? 0);
  slot.hidden = false;
  const btn = document.getElementById("coachGradeShowBetter");
  if (btn) btn.hidden = true;
}

export function cancelRetryGrade(): void {
  gradeToken = -1;
  coach?.cancelGrade();
  if (gradeFinding) {
    const e = grades.get(gradeFinding.round);
    if (e?.status === "checking") grades.delete(gradeFinding.round);
  }
  gradeFinding = null;
  closeGradeCard();
}

export function forgetFindingGrade(round: number): void {
  grades.delete(round);
}

export function findingByRound(round: number): CoachFinding | null {
  const r = displayedReport() ?? lastReport ?? coach?.report() ?? null;
  if (!r) return null;
  return r.findings.find((f) => f.round === round) ?? null;
}

export function initCoachPanel(h: CoachPanelHost): void {
  host = h;
  const toggle = document.getElementById("coachToggle") as HTMLInputElement | null;
  if (toggle) {
    toggle.checked = coachPref();
    toggle.addEventListener("change", () => setCoachPref(toggle.checked));
  }
  $panel().addEventListener("click", (ev) => {
    const t = (ev.target as HTMLElement).closest("button") as HTMLButtonElement | null;
    if (!t) return;
    const round = Number(t.dataset.round);
    if (!Number.isFinite(round)) return;
    if (t.classList.contains("coach-show-turn")) host?.openHistory({ round });
    if (t.classList.contains("coach-play-again")) host?.playFromRound(round);
  });
  $grade().addEventListener("click", (ev) => {
    const t = (ev.target as HTMLElement).closest("button") as HTMLButtonElement | null;
    if (!t) return;
    if (t.id === "coachGradeBack") {
      host?.backToReview();
      return;
    }
    if (t.id === "coachGradeDismiss") {
      hideCoachGrade();
      return;
    }
    if (t.id === "coachGradeShowBetter") {
      revealBetterPlay();
      return;
    }
    if (t.id === "coachGradeRetry") {
      const round = Number(t.dataset.round);
      if (Number.isFinite(round)) host?.playFromRound(round);
    }
  });
}

export function resetCoachForGame(opts: { mode: Mode; human: 0 | 1 | null; deckInfo: "open" | "closed" }): void {
  killCoach();
  fedTurns = [];
  lastReport = null;
  overlay = null;
  finished = false;
  grades.clear();
  cancelRetryGrade();
  modeThisGame = opts.mode;
  enabledThisGame = opts.mode === "vs-bot" && opts.human != null && coachPref();
  seat = opts.human ?? 0;
  deckInfo = opts.deckInfo;
  hidePanel();
}

export function disposeCoach(): void {
  killCoach();
  fedTurns = [];
  lastReport = null;
  overlay = null;
  finished = false;
  enabledThisGame = false;
  modeThisGame = null;
  grades.clear();
  cancelRetryGrade();
  hidePanel();
}

export function addCoachTurn(turn: CoachTurn): void {
  if (!enabledThisGame || finished) return;
  fedTurns.push(turn);
  if (!coach) coach = createCoach();
  coach.addTurn(turn);
}

export function undoCoachRound(round: number): void {
  fedTurns = fedTurns.filter((t) => t.round < round);
  overlay = null;
  finished = false;
  hidePanel();
  if (!enabledThisGame) return;
  killCoach();
  lastReport = null;
  if (!fedTurns.length) {
    coach = null;
    return;
  }
  coach = createCoach();
  for (const t of fedTurns) coach.addTurn(t);
}

export function setCoachPaused(on: boolean): void {
  coach?.setPaused(on);
}

export function finishCoach(): void {
  if (!enabledThisGame) {
    hidePanel();
    return;
  }
  finished = true;
  if (!coach) {
    lastReport = { findings: [], turns: [], checked: 0, total: 0, done: true };
  } else {
    coach.finish();
    lastReport = overlay ?? coach.report();
  }
  const r = displayedReport();
  if (r) render(r);
}

export function showCoachPanel(): void {
  if (!panelShouldShow()) {
    hidePanel();
    return;
  }
  const r = displayedReport() ?? lastReport ?? coach?.report();
  if (r) render(r);
}

export function showCoachReport(report: CoachReport): void {
  enabledThisGame = true;
  modeThisGame = "vs-bot";
  finished = true;
  overlay = { ...report, findings: sortFindings(report.findings) };
  lastReport = overlay;
  const outcome = document.getElementById("outcomeScreen");
  const table = document.getElementById("table");
  if (outcome) outcome.hidden = false;
  if (table) table.hidden = true;
  for (const id of ["startScreen", "replayScreen", "mulliganBar", "watchBar", "passCover"]) {
    const el = document.getElementById(id);
    if (el) el.hidden = true;
  }
  const sandbox = document.getElementById("sandboxBar");
  if (sandbox) sandbox.hidden = false;
  render(overlay);
}

export function currentCoach(): Coach | null {
  return coach;
}
