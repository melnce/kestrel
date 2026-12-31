import "@fontsource/barlow/latin-400.css";
import "@fontsource/barlow/latin-500.css";
import "@fontsource/barlow/latin-600.css";
import "@fontsource/barlow/latin-700.css";
import "@fontsource/barlow-condensed/latin-600.css";
import "@fontsource/barlow-condensed/latin-700.css";
import init, { Game, catalog as catalogFn, version as versionFn, botPolicies as botPoliciesFn } from "../pkg/kestrel_wasm.js";
import { initAlignments, alignmentTitle, kindTitle, normalizeAlignment } from "./alignment.ts";
import { formatCardText } from "./cardText.ts";
import { artEnabled, artImgHtml, markArtFailed, setArtEnabled } from "./art.ts";
import {
  shutdownBotWorkers,
  takeLastSearchPlan,
  workerBot,
  workerKillHelper,
  workerParStatus,
  workerPlan,
  workerPlanDecision,
  type Bot,
} from "./bot.ts";
import {
  atHistoryEnd,
  atHistoryStart,
  currentHistoryStep,
  fillRoundSelect,
  historyJumpRound,
  historyJumpStep,
  historyNext as stepHistoryNext,
  historyPrev as stepHistoryPrev,
  lastRoundCursor,
  lastRoundCursorAtEnd,
  livePlaybackSteps,
  popLastRound,
  previousHistoryStep,
  withRevealStart,
  REVEAL_START_LABEL,
  type HistoryCursor,
  type HistoryRound,
} from "./history.ts";
import { rebuildHistoryFromRecord } from "./history-rebuild.ts";
import { emptyPick, ghostSpaces, highlights, nextPick, type PickState } from "./plan.ts";
import { humanPlaces } from "./places.ts";
import {
  animationsEnabled,
  animationsPref,
  cancelBoardAnimations,
  boardEvents,
  impactDelay,
  playBoardAnimations,
  setAnimationsEnabled,
} from "./anim.ts";
import {
  esc,
  headerView,
  paintSideMana,
  setSideNames,
  renderBoard,
  renderHand,
  renderLegendary,
  renderPlanList,
  viewDiff,
} from "./render.ts";
import { initGestures, lastPointerWasTouch } from "./gestures.ts";
import {
  initSound,
  playResultSound,
  playSample,
  playStepSounds,
  setSoundEnabled,
  setSoundVolume,
  soundEnabled,
  soundVolume,
} from "./sound.ts";
import { initDeckPicker, paintDeckButtons } from "./deckPicker.ts";
import { recentGameHtml, renderDeckPreview, renderOutcomeHero, seatRoles } from "./screens.ts";
import { answerPuzzle, endPuzzle, initPuzzles, puzzleActive, showPuzzleVerdict } from "./puzzles.ts";
import { downloadJson, loadRecent, saveRecent } from "./storage.ts";
import { Coach, coachReview, gradeVerdict, stageSeed, type CoachReport } from "./coach.ts";
import {
  addCoachTurn,
  beginRetryGrade,
  cancelRetryGrade,
  currentCoach,
  disposeCoach,
  findingByRound,
  finishCoach,
  forgetFindingGrade,
  hideCoachGrade,
  initCoachPanel,
  mountCoachGrade,
  resetCoachForGame,
  setCoachPaused,
  showCoachPanel,
  showCoachReport,
  syncCoachToggle,
  undoCoachRound,
} from "./coach-panel.ts";
import type { BotPolicyInfo, Catalog, CatalogDeck, GameView, Mode, Plan, Play, Policy, RecordJson, ResolveResult, StepView } from "./types.ts";
import { handCards, isRecordJson, isSnapshotJson, playHandUid } from "./types.ts";
import {
  backfillRecentGames,
  formatUploadOk,
  newGameId,
  retryQueuedUploads,
  uploadEnvelope,
  type ReplayResult,
  type SandboxMeta,
  type SearchReport,
} from "./upload.ts";

type KestrelWindow = Window & {
  __kestrel?: {
    view: (v: number) => GameView;
    catalog: Catalog;
    game: Game | null;
    Game: typeof Game;
    plans: () => [Plan, Plan];
    setPlan: (p: 0 | 1, plan: Plan) => void;
    workerPlan: typeof workerPlan;
    workerPlanDecision: typeof workerPlanDecision;
    workerParStatus: typeof workerParStatus;
    workerKillHelper: typeof workerKillHelper;
    coachReview: typeof coachReview;
    Coach: typeof Coach;
    coach: Coach | null;
    showCoachReport: (r: CoachReport) => void;
    gradeVerdict: typeof gradeVerdict;
    stageSeed: typeof stageSeed;
  };
  __kestrelBlockHelpers?: boolean;
  __kestrelHelpers?: number;
  __kestrelHangWorlds?: boolean;
  __kestrelFailWorlds?: boolean;
  /** Tests: delay the bot's plan from finishing so Reveal can be pressed while it thinks. */
  __kestrelHoldBotPlan?: Promise<void>;
  __kestrelHangMs?: number;
};

const $ = <T extends HTMLElement>(id: string): T => {
  const el = document.getElementById(id);
  if (!el) throw new Error(`#${id} missing`);
  return el as T;
};

let cat: Catalog;
let version = "dev";
let game: Game | null = null;
let mode: Mode = "vs-bot";
let seed = 1;
let deckJson: [string, string] = ["", ""];
let human: 0 | 1 | null = null;
let bots: [Bot | null, Bot | null] = [null, null];
let policies: [Policy, Policy] = ["strongest", "matrix"];
let planGen = 0;
let readyGen: number | null = null;
let botPlanWait: Promise<void> | null = null;
let showBotHand = false;
let plans: [Plan, Plan] = [[], []];
let pick: PickState = emptyPick();
let legal: Play[] = [];
let acting: 0 | 1 = 0;
let pass: { player: 0 | 1; kind: "mulligan" | "plan" } | null = null;
let mulliganBits = 0;
let reveal: { result: ResolveResult; i: number; auto: boolean; timer: number | null } | null = null;
let replayPlayback: { roundIndex: number; i: number } | null = null;
let undoSnap: string | null = null;
let gameHistory: HistoryRound[] = [];
let historyCursor: HistoryCursor | null = null;
let historyFrom: "plan" | "reveal" | "outcome" | "watch" | null = null;
let watchPlaying = false;
let watchGen = 0;
let loadedRecord: RecordJson | null = null;
let scrub = 0;
let bottom: 0 | 1 = 0;
let outcomeSaved = false;
let planAnimFrom: GameView | null = null;

type VsBotSession = {
  id: string;
  startedAt: string;
  humanSide: "a" | "b";
  botSide: "a" | "b";
  botPolicy: Policy;
  deckInfo: DeckInfoMode;
  undoCount: number;
  startedFrom: "new" | "position" | "replay";
  showBotHandUsed: boolean;
  seed: number;
  uploadedFinished: boolean;
  abandonedSent: boolean;
  search: SearchReport;
};

let vsBot: VsBotSession | null = null;

type ReviewHold = {
  game: Game;
  history: HistoryRound[];
  vsBot: VsBotSession;
  human: 0 | 1;
  bottom: 0 | 1;
  seed: number;
  deckJson: [string, string];
  policies: [Policy, Policy];
  showBotHand: boolean;
  outcomeSaved: boolean;
  loadedRecord: RecordJson | null;
  scrollTop: number;
  undoSnap: string | null;
};

let reviewHold: ReviewHold | null = null;
let retryFloorRound: number | null = null;
let retryGradeRound: number | null = null;
let retryGradeAttempt = 0;

function other(p: 0 | 1): 0 | 1 {
  return p === 0 ? 1 : 0;
}

type DeckInfoMode = "open" | "closed";

function readDeckInfo(): DeckInfoMode {
  return ($("deckInfoSelect") as HTMLSelectElement).value as DeckInfoMode;
}

function syncDeckInfoLabels(): void {
  const watch = ($("modeSelect") as HTMLSelectElement).value === "watch";
  $("deckInfoClosedOpt").textContent = watch
    ? "Closed (bots guess each other's list)"
    : "Closed (bot guesses your list)";
  $("deckInfoOpenOpt").textContent = watch
    ? "Open (bots know each other's list, not the hand)"
    : "Open (bot knows your list, not your hand)";
}

function headerModeLabel(): string {
  if (puzzleActive()) return "missed win";
  if (game && (mode === "vs-bot" || mode === "watch")) {
    return `${mode}, ${readDeckInfo()} lists`;
  }
  return mode;
}

function parseView(viewer: number): GameView {
  if (!game) throw new Error("no game");
  return JSON.parse(game.view(viewer)) as GameView;
}

function god(): GameView {
  return parseView(-1);
}

function fxFor(board: HTMLElement): HTMLElement {
  if (board.id === "replayBoard") return $("replayFxLayer");
  return $("fxLayer");
}

function paintBoard(
  board: HTMLElement,
  view: GameView,
  opts: {
    bottom: 0 | 1;
    highlights: ReturnType<typeof highlights>;
    ghosts: { l: number; s: number; name: string; id?: string }[];
    catalog?: Catalog;
    prev?: GameView;
    label?: string;
    animate: boolean;
    showChanged?: boolean;
  },
): void {
  const fx = fxFor(board);
  cancelBoardAnimations(board, fx);
  const changed = opts.showChanged === false ? [] : viewDiff(opts.prev, view);
  renderBoard(board, view, {
    bottom: opts.bottom,
    highlights: opts.highlights,
    ghosts: opts.ghosts,
    changed,
    catalog: opts.catalog,
  });
  if (opts.animate) {
    const events = opts.prev ? boardEvents(opts.prev, view) : [];
    playBoardAnimations({ board, fxLayer: fx, events, label: opts.label, bottom: opts.bottom });
    playStepSounds(events, impactDelay(opts.label));
  }
}

function syncAnimToggles(): void {
  const on = animationsEnabled();
  ($("animToggle") as HTMLInputElement).checked = animationsPref();
  ($("animToggleLive") as HTMLInputElement).checked = animationsPref();
  document.body.classList.toggle("kestrel-anim-on", on);
}

function syncSoundControls(): void {
  const on = soundEnabled();
  for (const id of ["soundToggle", "soundToggleLive"]) ($(id) as HTMLInputElement).checked = on;
  for (const id of ["soundVolume", "soundVolumeLive"]) {
    const range = $(id) as HTMLInputElement;
    range.value = String(soundVolume());
    range.disabled = !on;
  }
}

function initSoundControls(): void {
  initSound();
  for (const id of ["soundToggle", "soundToggleLive"]) {
    $(id).addEventListener("change", (ev) => {
      setSoundEnabled((ev.target as HTMLInputElement).checked);
      syncSoundControls();
      playSample();
    });
  }
  for (const id of ["soundVolume", "soundVolumeLive"]) {
    $(id).addEventListener("input", (ev) => {
      setSoundVolume(Number((ev.target as HTMLInputElement).value));
      syncSoundControls();
    });
    $(id).addEventListener("change", playSample);
  }
  syncSoundControls();
}

/** Against the bot the tune is the person's result; otherwise someone always wins. */
function playOutcomeSound(view: GameView): void {
  const o = view.outcome;
  if (o == null || o === "draw") playResultSound("draw");
  else playResultSound(human != null && o.win !== human ? "lose" : "win");
}

function expose(): void {
  (window as KestrelWindow).__kestrel = {
    view: (v) => (game ? (JSON.parse(game.view(v)) as GameView) : ({} as GameView)),
    catalog: cat,
    game,
    Game,
    plans: () => plans,
    setPlan: (p, plan) => {
      if (p === 0 || p === 1) plans[p] = plan;
    },
    workerPlan,
    workerPlanDecision,
    workerParStatus,
    workerKillHelper,
    coachReview,
    Coach,
    get coach() {
      return currentCoach();
    },
    showCoachReport,
    gradeVerdict,
    stageSeed,
  };
}

function err(msg: string): void {
  const b = $("errBanner");
  b.hidden = !msg;
  b.textContent = msg;
}

function deckPayload(d: CatalogDeck): string {
  return JSON.stringify({ name: d.name, legendary: d.legendary, cards: d.cards });
}

function fillPolicies(): void {
  const list = JSON.parse(botPoliciesFn()) as BotPolicyInfo[];
  for (const id of ["policyASelect", "policyBSelect", "vsBotPolicy"] as const) {
    const sel = $(id) as HTMLSelectElement;
    sel.innerHTML = "";
    for (const p of list) {
      const o = document.createElement("option");
      o.value = p.id;
      o.textContent = `${p.id.charAt(0).toUpperCase()}${p.id.slice(1)}`;
      o.title = p.description;
      sel.appendChild(o);
    }
    // First list entry is `strongest`. No saved policy preference exists.
    // vs-bot and watch A keep that default; watch B stays historical `matrix`.
    if (id === "policyBSelect") {
      sel.value = "matrix";
    }
  }
}

function deckOption(d: CatalogDeck): HTMLOptionElement {
  const o = document.createElement("option");
  o.value = d.file;
  o.textContent = `${d.name} (${d.legendary})`;
  return o;
}

function findStarter(file: string, legendary: string): CatalogDeck | undefined {
  const isStarter = (d: CatalogDeck) => !d.meta && !d.clash && !d.mine;
  return (
    cat.decks.find((d) => isStarter(d) && d.file === file) ??
    cat.decks.find((d) => isStarter(d) && d.legendary === legendary)
  );
}

function nameDeckOption(d: CatalogDeck): HTMLOptionElement {
  const o = document.createElement("option");
  o.value = d.file;
  o.textContent = d.name;
  return o;
}

function fillDecks(): void {
  const starters = cat.decks.filter((d) => !d.meta && !d.clash && !d.mine);
  const mine = cat.decks.filter((d) => d.mine);
  const clashes = cat.decks.filter((d) => d.clash);
  const metas = cat.decks.filter((d) => d.meta);
  for (const id of ["deckASelect", "deckBSelect"] as const) {
    const sel = $(id) as HTMLSelectElement;
    sel.innerHTML = "";
    if (mine.length) {
      const group = document.createElement("optgroup");
      group.label = "My decks";
      for (const d of mine) group.appendChild(nameDeckOption(d));
      sel.appendChild(group);
    }
    for (const d of starters) sel.appendChild(deckOption(d));
    if (clashes.length) {
      const group = document.createElement("optgroup");
      group.label = "Christmas Clash top 8";
      for (const d of clashes) group.appendChild(nameDeckOption(d));
      sel.appendChild(group);
    }
    if (metas.length) {
      const group = document.createElement("optgroup");
      group.label = "Meta decks";
      for (const d of metas) group.appendChild(deckOption(d));
      sel.appendChild(group);
    }
  }
  const king = findStarter("king-arthur.json", "king-arthur");
  const pigs = findStarter("three-pigs.json", "three-not-so-little-pigs");
  if (king) ($("deckASelect") as HTMLSelectElement).value = king.file;
  if (pigs) ($("deckBSelect") as HTMLSelectElement).value = pigs.file;
  paintDeckPreviews();
}

function paintDeckPreviews(): void {
  if ($("startScreen").hidden) return;
  paintDeckButtons(cat);
  const m = ($("modeSelect") as HTMLSelectElement).value as Mode;
  const roles = seatRoles(m, ($("humanSideSelect") as HTMLSelectElement).value);
  for (const [i, side] of (["A", "B"] as const).entries()) {
    const file = ($(`deck${side}Select`) as HTMLSelectElement).value;
    renderDeckPreview($(`deck${side}Preview`), cat.decks.find((d) => d.file === file), cat, roles[i]!);
  }
}

function fillRecent(): void {
  const ul = $("recentList");
  ul.innerHTML = "";
  const games = loadRecent();
  $("recentBlock").hidden = games.length === 0;
  for (const g of games) {
    const li = document.createElement("li");
    const btn = document.createElement("button");
    btn.type = "button";
    btn.innerHTML = recentGameHtml(g, cat);
    btn.addEventListener("click", () => openRecord(g.record));
    li.appendChild(btn);
    ul.appendChild(li);
  }
}

function isHuman(p: number): boolean {
  if (mode === "hotseat") return true;
  if (mode === "watch") return false;
  return human === p;
}

function hideAll(): void {
  $("startScreen").hidden = true;
  // Card names of the bot's deck must not linger in the page during a game.
  $("deckAPreview").replaceChildren();
  $("deckBPreview").replaceChildren();
  $("replayScreen").hidden = true;
  $("puzzleScreen").hidden = true;
  $("outcomeScreen").hidden = true;
  $("table").hidden = true;
  $("mulliganBar").hidden = true;
  $("planPanel").hidden = true;
  $("revealBar").hidden = true;
  $("watchBar").hidden = true;
  $("sandboxBar").hidden = true;
  $("passCover").hidden = true;
  $("botThinking").hidden = true;
  setAdvanceMode("plan");
}

function canStepBackToLastRound(): boolean {
  if (!gameHistory.length || historyFrom || !game) return false;
  if (pass || reveal) return false;
  const v = god();
  if (v.phase !== "Plan" || !isHuman(acting)) return false;
  return true;
}

function syncReadyLabel(): void {
  $("readyBtn").textContent = mode === "hotseat" && acting === 0 ? "Ready" : "Reveal";
}

function syncAutoBtn(): void {
  $("revealAuto").textContent = reveal?.auto ? "Pause" : "Auto";
}

function setAdvanceMode(kind: "plan" | "reveal" | "history"): void {
  $("planBody").hidden = kind !== "plan";
  $("revealBar").hidden = kind === "plan";
  $("clearPlanBtn").hidden = kind !== "plan";
  $("readyBtn").hidden = kind !== "plan";
  const prev = $("revealPrev") as HTMLButtonElement;
  const next = $("revealNext") as HTMLButtonElement;
  const auto = $("revealAuto") as HTMLButtonElement;
  const skip = $("revealSkip") as HTMLButtonElement;
  prev.hidden = false;
  next.hidden = false;
  if (kind === "plan") {
    prev.disabled = !canStepBackToLastRound();
    next.disabled = true;
    auto.hidden = false;
    auto.disabled = true;
    skip.hidden = false;
    skip.disabled = true;
    $("historyBackBtn").hidden = true;
    $("historyRoundRow").hidden = true;
    syncReadyLabel();
  } else if (kind === "reveal") {
    next.disabled = false;
    auto.hidden = false;
    auto.disabled = false;
    skip.hidden = false;
    skip.disabled = false;
    $("historyBackBtn").hidden = true;
    $("historyRoundRow").hidden = true;
  } else {
    next.disabled = false;
    auto.hidden = true;
    skip.hidden = true;
    $("historyBackBtn").hidden = false;
    $("historyRoundRow").hidden = false;
  }
  syncAutoBtn();
}

function idOf(uid: number, view: GameView): string {
  for (const p of view.players) {
    for (const c of handCards(p.hand)) {
      if (c.uid === uid) return c.id;
    }
  }
  for (const side of view.board) {
    for (const lane of side) {
      for (const u of lane) {
        if (u && u.uid === uid) return u.id;
      }
    }
  }
  return "";
}

function nameOf(uid: number, view: GameView): string {
  for (const p of view.players) {
    for (const c of handCards(p.hand)) {
      if (c.uid === uid) return c.name;
    }
  }
  for (const side of view.board) {
    for (const lane of side) {
      for (const u of lane) {
        if (u && u.uid === uid) return u.name;
      }
    }
  }
  const c = cat.cards.find((x) => x.id === String(uid));
  return c?.name ?? `#${uid}`;
}

function viewerForPaint(): number {
  if (mode === "watch") return -1;
  if (mode === "vs-bot" && showBotHand) return -1;
  if (mode === "hotseat") return acting;
  if (human != null) return human;
  return 0;
}

function paint(): void {
  expose();
  const ver = version;
  if (viewingHistory()) {
    planAnimFrom = null;
    showHistoryStep();
    return;
  }
  if (!game) {
    planAnimFrom = null;
    headerView(null, headerModeLabel(), ver, null);
    paintSideMana(null, bottom, { acting: null, humanPlanning: false, planManaLeft: null });
    return;
  }
  const base = parseView(viewerForPaint());
  const godView = god();
  const humanPlanning = base.phase === "Plan" && isHuman(acting) && !pass && !reveal;
  const view =
    humanPlanning && game
      ? (JSON.parse(game.planView(acting, JSON.stringify(plans[acting]), viewerForPaint())) as GameView)
      : base;
  const remaining =
    humanPlanning && game ? game.planManaLeft(acting, JSON.stringify(plans[acting])) : null;
  const sideManaOpts = {
    acting,
    humanPlanning,
    planManaLeft: remaining,
  };
  setSideNames(sideNames());
  headerView(view, headerModeLabel(), ver, mode === "hotseat" ? acting : human, remaining);
  paintSideMana(godView, bottom, sideManaOpts);
  if (view.phase === "Over") {
    planAnimFrom = null;
    showOutcome(godView);
    return;
  }
  const used = plans[acting].map(playHandUid).filter((u): u is number => u != null);
  const next = nextPick(legal, pick, acting);
  const hls = highlights(next, acting);
  const ghosts = ghostSpaces(plans[acting]).map((g) => ({
    l: g.l,
    s: g.s,
    name: nameOf(g.hand, godView),
    id: idOf(g.hand, godView),
  }));
  const from = planAnimFrom;
  planAnimFrom = null;
  paintBoard($("board"), view, {
    bottom,
    highlights: hls,
    ghosts,
    catalog: cat,
    prev: from ?? undefined,
    animate: Boolean(from),
    showChanged: false,
  });
  paintHands(view, {
    selectedUid: pick.hand,
    used: acting === bottom ? used : [],
    playable: humanPlanning && acting === bottom ? new Set(legal.map(playHandUid)) : undefined,
  });
  renderPlanList($("planList"), isHuman(acting) && !pass ? plans[acting] : [], (uid) => nameOf(uid, godView), {
    acting,
    nameChar: (p, l, s) => view.board[p]?.[l]?.[s]?.name ?? null,
  });
  const choiceRow = $("choiceRow");
  if (next.t === "choice") {
    choiceRow.innerHTML = next.options
      .map(
        (c) =>
          `<button type="button" data-act="choice" data-i="${c}" aria-label="Choice ${c + 1}">Choice ${c + 1}</button>`,
      )
      .join("");
  } else {
    choiceRow.innerHTML = "";
  }
}

function shouldHideHand(p: number): boolean {
  if (mode === "watch") return false;
  if (mode === "hotseat") {
    // Shared screen: hide both hands on the pass cover, during reveal, and in history.
    if (pass || reveal || historyFrom) return true;
    return p !== acting;
  }
  if (mode === "vs-bot") {
    if (isHuman(p)) return false;
    return !showBotHand;
  }
  return false;
}

function paintHands(view: GameView, extra: { selectedUid: number | null; used: number[]; playable?: Set<number | null> }): void {
  renderHand($("topHand"), view, other(bottom), {
    hidden: shouldHideHand(other(bottom)),
    selectedUid: null,
    used: [],
    ownerLabel: (other(bottom) === 0 ? "Player A" : "Player B") + " hand",
  });
  renderHand($("bottomHand"), view, bottom, {
    hidden: shouldHideHand(bottom),
    selectedUid: extra.selectedUid,
    used: extra.used,
    playable: extra.playable,
    ownerLabel: (bottom === 0 ? "Player A" : "Player B") + " hand",
  });
  const topP = other(bottom);
  renderLegendary($("topLegendary"), view, topP, cat, {
    ownerLabel: topP === 0 ? "Player A" : "Player B",
  });
  renderLegendary($("bottomLegendary"), view, bottom, cat, {
    ownerLabel: bottom === 0 ? "Player A" : "Player B",
  });
  paintRevealOrder(view);
}

function playerLetter(p: number): "A" | "B" {
  return p === 0 ? "A" : "B";
}

function revealOrderText(p: number, priority: number): string {
  return p === priority ? "Reveals first this round" : "Reveals second";
}

function paintRevealOrder(view: GameView): void {
  const topP = other(bottom);
  const top = $("topRevealOrder");
  const bot = $("bottomRevealOrder");
  let pri = view.priority;
  if (historyFrom && historyCursor) {
    const steps = gameHistory[historyCursor.roundIndex]?.steps;
    if (steps) pri = roundPriority(steps);
  } else if (reveal) {
    pri = roundPriority(reveal.result.steps);
  }
  const first = pri;
  top.textContent = revealOrderText(topP, first);
  bot.textContent = revealOrderText(bottom, first);
  top.classList.toggle("first", topP === first);
  bot.classList.toggle("first", bottom === first);
}

function freezeRevealOrderHeader(steps: { label: string; view?: GameView }[], fallback: GameView): void {
  const s = steps.find((x) => playOwner(x.label) != null || isCombatStep(x.label));
  const view = s?.view ?? fallback;
  const n = !view.round ? 1 : view.round;
  $("revealOrderHeader").textContent = `Round ${n}: ${playerLetter(view.priority ?? 0)} reveals first`;
}

function playOwner(label: string): 0 | 1 | null {
  const m = /^([AB]) /.exec(label);
  if (!m) return null;
  return m[1] === "A" ? 0 : 1;
}

function isCombatStep(label: string): boolean {
  return label === "combat" || label.startsWith("combat ");
}

function roundPriority(steps: { label: string; view?: GameView }[]): number {
  const s = steps.find((x) => playOwner(x.label) != null || isCombatStep(x.label));
  return s?.view?.priority ?? steps[0]?.view?.priority ?? 0;
}

function revealBannerText(steps: { label: string; view?: GameView }[], i: number): string {
  const step = steps[i];
  if (!step) return "";
  if (step.label === REVEAL_START_LABEL) return "Reveal";
  const owner = playOwner(step.label);
  if (owner != null) {
    const pri = roundPriority(steps);
    const order = owner === pri ? "first" : "second";
    const idxs = steps.map((s, j) => (playOwner(s.label) === owner ? j : -1)).filter((j) => j >= 0);
    const k = idxs.indexOf(i) + 1;
    return `${playerLetter(owner)} reveals ${order} (${k}/${idxs.length})`;
  }
  if (isCombatStep(step.label)) return "Combat";
  return "";
}

function currentRecord(): RecordJson {
  if (!game) throw new Error("no game");
  return JSON.parse(game.record()) as RecordJson;
}

function sandboxMetaFor(status: "finished" | "abandoned"): SandboxMeta {
  const rec = currentRecord();
  const view = god();
  return {
    v: 1,
    id: vsBot!.id,
    startedAt: vsBot!.startedAt,
    savedAt: new Date().toISOString(),
    mode: "vs-bot",
    status,
    outcome: view.outcome,
    rounds: rec.rounds.length,
    seed: vsBot!.seed,
    humanSide: vsBot!.humanSide,
    botSide: vsBot!.botSide,
    botPolicy: vsBot!.botPolicy,
    deckInfo: vsBot!.deckInfo,
    undoCount: vsBot!.undoCount,
    startedFrom: vsBot!.startedFrom,
    showBotHandUsed: vsBot!.showBotHandUsed,
    engineVersion: version,
  };
}

function persistFinished(opts?: { keepalive?: boolean }): void {
  if (!game) return;
  const view = god();
  if (!outcomeSaved) {
    outcomeSaved = true;
    saveRecent(JSON.parse(game.record()) as RecordJson, `${mode} round ${view.round}`, {
      mode,
      round: view.round,
      legendaries: [view.players[0].legendary, view.players[1].legendary],
      outcome: view.outcome,
      human,
    });
    $("uploadStatus").textContent = "";
  }
  if (mode === "vs-bot" && vsBot && !vsBot.uploadedFinished) {
    vsBot.uploadedFinished = true;
    vsBot.abandonedSent = true;
    $("uploadStatus").textContent = "Uploading…";
    const search = vsBot.search.plans.length ? vsBot.search : undefined;
    uploadEnvelope(
      { ...sandboxMetaFor("finished"), record: currentRecord(), ...(search ? { search } : {}) },
      {
        keepalive: opts?.keepalive,
        onStatus: (s) => {
          $("uploadStatus").textContent =
            s === "ok" ? formatUploadOk(search) : "Upload failed, will retry";
        },
      },
    );
  }
}

function maybeAbandon(opts?: { keepalive?: boolean }): void {
  if (!vsBot || !game) return;
  if (vsBot.uploadedFinished || vsBot.abandonedSent) return;
  let phase: GameView["phase"];
  try {
    phase = god().phase;
  } catch {
    return;
  }
  if (phase === "Over") {
    persistFinished({ keepalive: opts?.keepalive });
    return;
  }
  if (currentRecord().rounds.length < 1) return;
  vsBot.abandonedSent = true;
  const search = vsBot.search.plans.length ? vsBot.search : undefined;
  uploadEnvelope(
    { ...sandboxMetaFor("abandoned"), record: currentRecord(), ...(search ? { search } : {}) },
    { keepalive: opts?.keepalive },
  );
}

function markBotHandShown(): void {
  if (vsBot && showBotHand) vsBot.showBotHandUsed = true;
}

function replayRecord(record: RecordJson): ReplayResult {
  const g = Game.fromRecord(JSON.stringify(record), record.rounds.length);
  try {
    const v = JSON.parse(g.view(-1)) as GameView;
    return { over: v.phase === "Over", outcome: v.outcome };
  } finally {
    g.free();
  }
}

function showOutcome(view: GameView, opts?: { persist?: boolean }): void {
  // Winner/draw text only — no hands. God-view review of the finished game.
  hideAll();
  $("outcomeScreen").hidden = false;
  $("sandboxBar").hidden = false;
  syncBackToReview();
  const o = view.outcome;
  const text =
    o == null ? "Round cap — no winner." : o === "draw" ? "Draw." : `Player ${o.win === 0 ? "A" : "B"} wins.`;
  $("outcomeText").textContent = text;
  renderOutcomeHero($("outcomeHero"), view, cat, { human, bottom });
  if (opts?.persist !== false) playOutcomeSound(view);
  headerView(view, headerModeLabel(), version, null);
  paintSideMana(view, bottom, { acting: null, humanPlanning: false, planManaLeft: null });
  if (reviewHold) {
    showCoachPanel();
    mountCoachGrade("outcome");
    if (opts?.persist === false) return;
    persistFinished();
    return;
  }
  mountCoachGrade("panel");
  if (opts?.persist === false) {
    showCoachPanel();
    return;
  }
  persistFinished();
  finishCoach();
}

function refreshLegal(): void {
  if (!game || god().phase !== "Plan") {
    legal = [];
    return;
  }
  legal = JSON.parse(game.legalPlays(acting, JSON.stringify(plans[acting]))) as Play[];
}

function startPass(player: 0 | 1, kind: "mulligan" | "plan"): void {
  pass = { player, kind };
  const cover = $("passCover") as HTMLButtonElement;
  cover.hidden = false;
  cover.textContent = `Pass to Player ${player === 0 ? "A" : "B"} — click when ready`;
  $("table").hidden = true;
  $("mulliganBar").hidden = true;
  $("planPanel").hidden = true;
  if (game) headerView(god(), headerModeLabel(), version, player);
}

function afterPass(): void {
  if (!pass || !game) return;
  const { player, kind } = pass;
  pass = null;
  $("passCover").hidden = true;
  acting = player;
  bottom = player;
  $("table").hidden = false;
  $("sandboxBar").hidden = false;
  syncBackToReview();
  if (kind === "mulligan") {
    mulliganBits = 0;
    $("mulliganBar").hidden = false;
    paint();
  } else {
    plans[player] = [];
    pick = emptyPick();
    refreshLegal();
    $("planPanel").hidden = false;
    setAdvanceMode("plan");
    paint();
  }
}

function nextMulliganOrPlan(): void {
  if (!game) return;
  const v = god();
  if (v.phase === "Over") {
    paint();
    return;
  }
  if (v.phase === "Mulligan") {
    for (const p of [0, 1] as const) {
      if (!v.players[p].mulliganed) {
        if (isHuman(p) && mode === "hotseat") {
          startPass(p, "mulligan");
          return;
        }
        if (isHuman(p)) {
          acting = p;
          bottom = mode === "vs-bot" && human != null ? human : p;
          $("table").hidden = false;
          $("mulliganBar").hidden = false;
          $("sandboxBar").hidden = false;
          syncBackToReview();
          paint();
          return;
        }
        void botMulligan(p);
        return;
      }
    }
  }
  beginPlanning();
}

function setBotThinking(on: boolean): void {
  $("botThinking").hidden = !on;
  setCoachPaused(on);
}

/** Leave (or start) a planning turn: later Reveal presses for the old turn are ignored. */
function nextPlanGen(): void {
  planGen += 1;
  readyGen = null;
  ($("readyBtn") as HTMLButtonElement).disabled = false;
  $("botThinking").textContent = "Bot is thinking…";
}

function setReadyWaiting(on: boolean): void {
  ($("readyBtn") as HTMLButtonElement).disabled = on;
  $("botThinking").textContent = on ? "Bot is thinking, then the round reveals…" : "Bot is thinking…";
}

function snapshotNow(): string {
  if (!game) throw new Error("no game");
  return game.snapshot();
}

function startBotPlan(p: 0 | 1): Promise<void> {
  const bot = bots[p];
  if (!game || !bot) return Promise.resolve();
  const gen = planGen;
  setBotThinking(true);
  return (async () => {
    const hold = (window as KestrelWindow).__kestrelHoldBotPlan;
    if (hold) await hold;
    if (gen !== planGen) return;
    const plan = await bot.plan(god());
    if (gen !== planGen) return;
    plans[p] = plan;
    if (mode === "vs-bot" && vsBot && vsBot.botPolicy === "strongest") {
      const entry = takeLastSearchPlan();
      if (entry) vsBot.search.plans.push(entry);
    }
    setBotThinking(false);
  })().catch((e) => {
    if (gen !== planGen) return;
    setBotThinking(false);
    err(String(e));
    throw e;
  });
}

async function botMulligan(p: 0 | 1): Promise<void> {
  const bot = bots[p];
  if (!game || !bot) return;
  setBotThinking(true);
  try {
    const mask = await bot.mulligan(god());
    if (!game) return;
    game.mulligan(p, mask);
  } finally {
    setBotThinking(false);
  }
  nextMulliganOrPlan();
}

function beginPlanning(): void {
  if (!game) return;
  nextPlanGen();
  const v = god();
  if (v.phase !== "Plan") {
    paint();
    return;
  }
  plans = [[], []];
  if (mode === "watch") {
    acting = 0;
    bottom = 0;
    $("table").hidden = false;
    $("watchBar").hidden = false;
    $("sandboxBar").hidden = false;
    paint();
    if (watchPlaying) void watchTick();
    return;
  }
  if (mode === "vs-bot") {
    acting = human ?? 0;
    bottom = human ?? 0;
    pick = emptyPick();
    refreshLegal();
    $("table").hidden = false;
    $("planPanel").hidden = false;
    setAdvanceMode("plan");
    $("sandboxBar").hidden = false;
    syncBackToReview();
    if (reviewHold) mountCoachGrade("panel");
    $("showBotHandBtn").hidden = false;
    $("showBotHandBtn").textContent = showBotHand ? "Hide bot hand" : "Show bot hand";
    const botP = (1 - (human ?? 0)) as 0 | 1;
    botPlanWait = startBotPlan(botP);
    paint();
    return;
  }
  startPass(0, "plan");
}

async function commitReady(p: 0 | 1): Promise<void> {
  if (mode === "hotseat") {
    if (p === 0) {
      if (pass) return;
      startPass(1, "plan");
      return;
    }
    if (readyGen === planGen) return;
    readyGen = planGen;
    await doResolve();
    return;
  }
  if (puzzleActive()) {
    if (readyGen === planGen) return;
    readyGen = planGen;
    const answer = answerPuzzle(plans[p]);
    if (!answer) {
      readyGen = null;
      return;
    }
    game?.free();
    game = answer.game;
    plans[1 - p] = answer.reply;
    await doResolve();
    return;
  }
  if (mode === "vs-bot") {
    if (readyGen === planGen) return;
    const gen = planGen;
    readyGen = gen;
    setReadyWaiting(true);
    try {
      if (!botPlanWait) {
        const botP = (1 - (human ?? 0)) as 0 | 1;
        botPlanWait = startBotPlan(botP);
      }
      await botPlanWait;
    } catch {
      if (gen === planGen) {
        readyGen = null;
        setReadyWaiting(false);
        botPlanWait = null;
      }
      return;
    }
    if (gen !== planGen) return;
    setBotThinking(false);
    await doResolve();
  }
}

async function doResolve(): Promise<void> {
  if (!game) return;
  const roundNum = god().round;
  undoSnap = game.snapshot();
  const startView = god();
  const committed: [Plan, Plan] = [[...plans[0]], [...plans[1]]];
  if (mode === "vs-bot" && human != null && !reviewHold && !puzzleActive()) {
    addCoachTurn({ round: roundNum, snapshot: undoSnap, plan: committed[human]! });
  }
  if (reviewHold && human != null && roundNum === retryGradeRound) {
    const finding = findingByRound(roundNum);
    if (finding) {
      retryGradeAttempt += 1;
      beginRetryGrade(finding, committed[human]!, retryGradeAttempt);
    }
  }
  const resolved = JSON.parse(game.resolve(JSON.stringify(plans[0]), JSON.stringify(plans[1]))) as ResolveResult;
  const result = withRevealStart(startView, committed, resolved);
  rememberResolvedRound(undoSnap, committed, result, roundNum);
  const dropped = [0, 1].filter((p) => result.accepted[p]! < plans[p].length);
  reveal = { result, i: 0, auto: false, timer: null };
  hideAll();
  $("table").hidden = false;
  $("revealBar").hidden = false;
  $("planPanel").hidden = false;
  setAdvanceMode("reveal");
  $("sandboxBar").hidden = false;
  syncBackToReview();
  if (reviewHold) mountCoachGrade("panel");
  const note = $("droppedNote");
  if (dropped.length) {
    note.hidden = false;
    note.textContent = dropped.map((p) => `Player ${p === 0 ? "A" : "B"}: ${result.accepted[p]} of ${plans[p].length} plays accepted`).join(" · ");
  } else {
    note.hidden = true;
  }
  showRevealStep();
}

function botMaskOwner(): number | null {
  if (mode !== "vs-bot" || showBotHand || human == null) return null;
  return 1 - human;
}

function maskNamedOwner(label: string, hideOwner: number): string {
  const letter = playerLetter(hideOwner);
  return label.replace(/([A-Za-z][\w .'-]*?) \(([AB])\)/g, (full, _name, who: string) =>
    who === letter ? `a character (${who})` : full,
  );
}

function maskPlayLabel(label: string, hideOwner: number): string {
  const letter = playerLetter(hideOwner);
  if (label.startsWith(`${letter} `)) {
    const at = / at L(\d) S(\d)(?:\s—[\s\S]*)?$/.exec(label);
    if (label.startsWith(`${letter} plays `) && at) {
      return `${letter} plays a face-down character at L${at[1]} S${at[2]}`;
    }
    if (label.startsWith(`${letter} casts `)) return `${letter} casts a spell`;
    const to = / to L(\d) S(\d)(?:\s—[\s\S]*)?$/.exec(label);
    if (label.startsWith(`${letter} moves `) && to) {
      return `${letter} moves a character to L${to[1]} S${to[2]}`;
    }
  }
  if (label.startsWith("combat ")) return maskNamedOwner(label, hideOwner);
  return label;
}

function fillStepList(
  el: HTMLElement,
  steps: { label: string; view?: GameView }[],
  current: number,
  round?: number,
  maskOwner: number | null = null,
): void {
  const pri = roundPriority(steps);
  const first = pri;
  const second = 1 - pri;
  const bits: string[] = [];
  let shownFirst = false;
  let shownSecond = false;
  let shownCombat = false;
  const prefix = round != null ? `Round ${round} · ` : "";
  const divider = (text: string): string => `<li class="step-divider">${esc(text)}</li>`;
  for (let i = 0; i < steps.length; i++) {
    let label = steps[i]!.label;
    if (maskOwner != null && i > current) label = maskPlayLabel(label, maskOwner);
    const owner = playOwner(label);
    const combat = isCombatStep(label);
    if (owner === first && !shownFirst) {
      bits.push(divider(`${prefix}${playerLetter(first)} reveals first`));
      shownFirst = true;
    }
    if (owner === second && !shownSecond) {
      if (!shownFirst) {
        bits.push(divider(`${prefix}${playerLetter(first)} reveals first`));
        shownFirst = true;
      }
      bits.push(divider(`${prefix}${playerLetter(second)} reveals second`));
      shownSecond = true;
    }
    if (combat && !shownCombat) {
      if (!shownFirst) {
        bits.push(divider(`${prefix}${playerLetter(first)} reveals first`));
        shownFirst = true;
      }
      if (!shownSecond) {
        bits.push(divider(`${prefix}${playerLetter(second)} reveals second`));
        shownSecond = true;
      }
      bits.push(divider("Combat"));
      shownCombat = true;
    }
    const cur = i === current ? ` class="current" aria-current="step"` : "";
    bits.push(`<li><button type="button" data-step="${i}"${cur}>${i + 1}. ${esc(humanPlaces(label))}</button></li>`);
  }
  el.innerHTML = bits.join("");
}

function scrollCurrentStepIntoList(): void {
  const list = $("stepList");
  const current = list.querySelector("button.current");
  if (!(current instanceof HTMLElement)) return;
  const listBox = list.getBoundingClientRect();
  const btnBox = current.getBoundingClientRect();
  if (btnBox.top < listBox.top) {
    list.scrollTop -= listBox.top - btnBox.top;
  } else if (btnBox.bottom > listBox.bottom) {
    list.scrollTop += btnBox.bottom - listBox.bottom;
  }
}

function syncHistoryBtn(): void {
  const disabled = gameHistory.length === 0;
  ($("historyBtn") as HTMLButtonElement).disabled = disabled;
  ($("outcomeHistoryBtn") as HTMLButtonElement).disabled = disabled;
  if (!historyFrom && !reveal && !$("planPanel").hidden) {
    ($("revealPrev") as HTMLButtonElement).disabled = !canStepBackToLastRound();
  }
}

function rememberResolvedRound(start: string, committed: [Plan, Plan], result: ResolveResult, round: number): void {
  gameHistory.push({
    round,
    start,
    plans: committed,
    accepted: result.accepted,
    steps: result.steps,
  });
  syncHistoryBtn();
}

function viewingHistory(): boolean {
  return historyFrom != null && historyCursor != null;
}

function showHistoryStep(): void {
  if (!viewingHistory() || !historyCursor) return;
  const round = gameHistory[historyCursor.roundIndex];
  if (!round) return;
  const steps = round.steps;
  const step = currentHistoryStep(gameHistory, historyCursor);
  $("revealBanner").textContent = revealBannerText(steps, historyCursor.stepIndex);
  $("stepLabel").textContent = step ? humanPlaces(step.label) : "End of round";
  $("stepCounter").textContent = steps.length ? `${historyCursor.stepIndex + 1} / ${steps.length}` : "0 / 0";
  ($("revealPrev") as HTMLButtonElement).disabled = atHistoryStart(gameHistory, historyCursor);
  const atEnd = atHistoryEnd(gameHistory, historyCursor);
  ($("revealNext") as HTMLButtonElement).disabled = atEnd && historyFrom !== "plan";
  fillRoundSelect($("historyRoundSelect") as HTMLSelectElement, gameHistory, historyCursor.roundIndex);
  const view = step?.view;
  if (!view) return;
  const prev = previousHistoryStep(gameHistory, historyCursor)?.view;
  headerView(view, headerModeLabel(), version, null);
  freezeRevealOrderHeader(steps, view);
  paintSideMana(view, bottom, { acting: null, humanPlanning: false, planManaLeft: null });
  paintBoard($("board"), view, {
    bottom,
    highlights: [],
    ghosts: [],
    catalog: cat,
    prev,
    label: step.label,
    animate: true,
  });
  paintHands(view, { selectedUid: null, used: [] });
  fillStepList($("stepList"), steps, historyCursor.stepIndex, round.round, botMaskOwner());
  scrollCurrentStepIntoList();
}

function openHistory(opts?: { at?: "start" | "end"; round?: number }): void {
  if (!gameHistory.length || historyFrom) return;
  stopRevealAuto();
  if (!$("outcomeScreen").hidden) historyFrom = "outcome";
  else if (reveal && !$("revealBar").hidden) historyFrom = "reveal";
  else if (mode === "watch" && $("planPanel").hidden) historyFrom = "watch";
  else historyFrom = "plan";
  if (opts?.round != null) {
    const i = gameHistory.findIndex((h) => h.round === opts.round);
    historyCursor = i >= 0 ? { roundIndex: i, stepIndex: 0 } : lastRoundCursor(gameHistory);
  } else if (opts?.at === "end") {
    historyCursor = lastRoundCursorAtEnd(gameHistory);
  } else {
    historyCursor = lastRoundCursor(gameHistory);
  }
  $("outcomeScreen").hidden = true;
  $("table").hidden = false;
  $("planPanel").hidden = false;
  $("revealBar").hidden = false;
  $("sandboxBar").hidden = false;
  syncBackToReview();
  setAdvanceMode("history");
  showHistoryStep();
}

function closeHistory(): void {
  const from = historyFrom;
  historyFrom = null;
  historyCursor = null;
  if (from == null) return;
  if (from === "outcome") {
    showOutcome(god(), { persist: false });
    return;
  }
  if (from === "reveal") {
    setAdvanceMode("reveal");
    $("table").hidden = false;
    $("planPanel").hidden = false;
    $("revealBar").hidden = false;
    $("sandboxBar").hidden = false;
    syncBackToReview();
    showRevealStep();
    return;
  }
  if (from === "watch") {
    setAdvanceMode("plan");
    $("revealBar").hidden = true;
    $("planPanel").hidden = true;
    $("table").hidden = false;
    $("watchBar").hidden = false;
    $("sandboxBar").hidden = false;
    syncBackToReview();
    paint();
    return;
  }
  setAdvanceMode("plan");
  $("revealBar").hidden = true;
  $("table").hidden = false;
  $("planPanel").hidden = false;
  $("sandboxBar").hidden = false;
  syncBackToReview();
  paint();
}

function onRevealPrev(): void {
  stopRevealAuto();
  if (viewingHistory() && historyCursor) {
    historyCursor = stepHistoryPrev(gameHistory, historyCursor);
    showHistoryStep();
    return;
  }
  if (reveal) {
    revealPrev();
    return;
  }
  if (canStepBackToLastRound()) openHistory({ at: "end" });
}

function onRevealNext(): void {
  stopRevealAuto();
  if (viewingHistory() && historyCursor) {
    if (atHistoryEnd(gameHistory, historyCursor) && historyFrom === "plan") {
      closeHistory();
      return;
    }
    historyCursor = stepHistoryNext(gameHistory, historyCursor);
    showHistoryStep();
    return;
  }
  revealNext();
}

function onRevealJump(i: number): void {
  if (viewingHistory() && historyCursor) {
    historyCursor = historyJumpStep(gameHistory, historyCursor.roundIndex, i);
    showHistoryStep();
    return;
  }
  revealJump(i);
}

function stopRevealAuto(): void {
  if (!reveal) {
    syncAutoBtn();
    return;
  }
  reveal.auto = false;
  if (reveal.timer != null) {
    window.clearTimeout(reveal.timer);
    reveal.timer = null;
  }
  syncAutoBtn();
}

function liveRevealSteps(): StepView[] {
  return reveal ? livePlaybackSteps(reveal.result.steps) : [];
}

function showRevealStep(): void {
  if (!reveal) return;
  const steps = liveRevealSteps();
  if (reveal.i >= steps.length) reveal.i = Math.max(0, steps.length - 1);
  const step = steps[reveal.i];
  $("revealBanner").textContent = revealBannerText(steps, reveal.i);
  $("stepLabel").textContent = step ? humanPlaces(step.label) : "End of round";
  $("stepCounter").textContent = steps.length ? `${reveal.i + 1} / ${steps.length}` : "0 / 0";
  ($("revealPrev") as HTMLButtonElement).disabled = reveal.i <= 0;
  ($("revealNext") as HTMLButtonElement).disabled = false;
  const view = step?.view ?? god();
  const prev = reveal.i > 0 ? steps[reveal.i - 1]?.view : undefined;
  headerView(view, headerModeLabel(), version, null);
  freezeRevealOrderHeader(steps, view);
  paintSideMana(view, bottom, { acting: null, humanPlanning: false, planManaLeft: null });
  paintBoard($("board"), view, {
    bottom,
    highlights: [],
    ghosts: [],
    catalog: cat,
    prev,
    label: step?.label,
    animate: true,
  });
  paintHands(view, { selectedUid: null, used: [] });
  fillStepList($("stepList"), steps, reveal.i, undefined, botMaskOwner());
  scrollCurrentStepIntoList();
  if (puzzleActive() && reveal.i >= steps.length - 1) {
    ($("revealNext") as HTMLButtonElement).disabled = true;
    showPuzzleVerdict();
  }
}

function finishReveal(): void {
  stopRevealAuto();
  const live = liveRevealSteps();
  if (puzzleActive() && reveal) {
    // A puzzle ends with its round: stay on the last step.
    reveal.i = live.length - 1;
    showRevealStep();
    return;
  }
  const onLast = Boolean(reveal && live.length && reveal.i >= live.length - 1);
  const from = onLast && reveal ? (live[reveal.i]?.view ?? null) : null;
  reveal = null;
  syncAutoBtn();
  $("revealBar").hidden = true;
  const v = game ? god() : null;
  if (!v) return;
  if (v.phase === "Over") {
    planAnimFrom = null;
    showOutcome(v);
    return;
  }
  planAnimFrom = from;
  beginPlanning();
}

function revealNext(): void {
  if (!reveal) return;
  const steps = liveRevealSteps();
  if (reveal.i + 1 >= steps.length) {
    finishReveal();
    return;
  }
  reveal.i += 1;
  showRevealStep();
}

function revealPrev(): void {
  if (!reveal) return;
  stopRevealAuto();
  if (reveal.i <= 0) return;
  reveal.i -= 1;
  showRevealStep();
}

function revealJump(i: number): void {
  if (!reveal) return;
  stopRevealAuto();
  const steps = liveRevealSteps();
  if (i < 0 || i >= steps.length) return;
  reveal.i = i;
  showRevealStep();
}

function speedMs(): number {
  const v = Number(($("watchSpeed") as HTMLInputElement).value);
  return Math.max(0, (10 - v) * 80);
}

let watchBusy = false;

async function watchOneRound(): Promise<void> {
  if (!game) return;
  const v = god();
  if (v.phase === "Over") {
    showOutcome(v);
    return;
  }
  if (v.phase === "Mulligan") {
    nextMulliganOrPlan();
    return;
  }
  const b0 = bots[0];
  const b1 = bots[1];
  if (!b0 || !b1) return;
  setBotThinking(true);
  try {
    plans[0] = await b0.plan(god());
    plans[1] = await b1.plan(god());
  } finally {
    setBotThinking(false);
  }
  const roundNum = god().round;
  undoSnap = game.snapshot();
  const startView = god();
  const committed: [Plan, Plan] = [[...plans[0]], [...plans[1]]];
  const resolved = JSON.parse(game.resolve(JSON.stringify(plans[0]), JSON.stringify(plans[1]))) as ResolveResult;
  const result = withRevealStart(startView, committed, resolved);
  rememberResolvedRound(undoSnap, committed, result, roundNum);
  const live = livePlaybackSteps(result.steps);
  reveal = { result, i: Math.max(0, live.length - 1), auto: false, timer: null };
  showRevealStep();
  finishReveal();
}

async function watchTick(): Promise<void> {
  if (watchBusy) return;
  watchBusy = true;
  const gen = watchGen;
  try {
    while (watchPlaying && game && gen === watchGen) {
      await watchOneRound();
      if (!game || god().phase === "Over") return;
      const wait = speedMs();
      if (wait) await new Promise((r) => window.setTimeout(r, wait));
    }
  } finally {
    watchBusy = false;
  }
}

function applyPickCommit(play: Play): void {
  plans[acting] = [...plans[acting], play];
  quietTap = true;
  pick = emptyPick();
  refreshLegal();
  paint();
}

/** A click that committed or cancelled a pick; the card popup then stays closed. */
let quietTap = false;

function planningInput(): boolean {
  return game != null && !reveal && !pass && !viewingHistory() && !$("planPanel").hidden && $("mulliganBar").hidden;
}

function pickFor(el: HTMLElement): PickState | null {
  const uid = Number(el.dataset.uid);
  if (!el.dataset.uid) return null;
  if (el.dataset.act === "hand") {
    return Number(el.dataset.owner) === acting ? { ...emptyPick(), hand: uid } : null;
  }
  return Number(el.dataset.p) === acting ? { ...emptyPick(), move: uid } : null;
}

function canDrag(el: HTMLElement): boolean {
  if (!planningInput() || (el as HTMLButtonElement).disabled) return false;
  const next = pickFor(el);
  return next != null && nextPick(legal, next, acting).t !== "idle";
}

function pickUp(el: HTMLElement): void {
  const next = pickFor(el);
  if (!next) return;
  pick = next;
  paint();
}

/** End of a drag. A lit target takes the same path as clicking it. */
function dropPick(target: HTMLElement | "board" | null): void {
  if (!planningInput()) return;
  if (target instanceof HTMLElement) {
    target.click();
    return;
  }
  // Plays without a place or target (most spells) go off anywhere on the board.
  const n = nextPick(legal, pick, acting);
  if (target === "board" && n.t === "commit") {
    applyPickCommit(n.play);
    return;
  }
  if (target === "board" && n.t === "choice") return;
  pick = emptyPick();
  paint();
}

function onTableClick(ev: Event): void {
  const t = (ev.target as HTMLElement).closest("[data-act]") as HTMLElement | null;
  if (!t || !game || reveal || viewingHistory()) return;
  const act = t.dataset.act;
  if (act === "hand") {
    if ($("mulliganBar").hidden === false) {
      const uid = Number(t.dataset.uid);
      const cards = handCards(parseView(acting).players[acting].hand);
      const i = cards.findIndex((c) => c.uid === uid);
      if (i >= 0) {
        mulliganBits ^= 1 << i;
        t.classList.toggle("highlight");
      }
      return;
    }
    if ($("planPanel").hidden) return;
    const uid = Number(t.dataset.uid);
    if (pick.hand === uid) {
      quietTap = true;
      pick = emptyPick();
      paint();
      return;
    }
    pick = { ...emptyPick(), hand: uid };
    const n = nextPick(legal, pick, acting);
    if (n.t === "commit") applyPickCommit(n.play);
    else {
      // Nothing legal to do with this card now: reading it is fine, selecting is not.
      if (n.t === "idle") pick = emptyPick();
      paint();
    }
    return;
  }
  if (act === "space") {
    const p = Number(t.dataset.p);
    const l = Number(t.dataset.l);
    const s = Number(t.dataset.s);
    const uid = t.dataset.uid ? Number(t.dataset.uid) : null;
    if ($("planPanel").hidden) return;
    const n = nextPick(legal, pick, acting);
    if (n.t === "spaces") {
      if (p !== acting || !n.options.some((o) => o.l === l && o.s === s)) {
        pick = emptyPick();
        paint();
        return;
      }
      pick = { ...pick, space: { l, s } };
      const n2 = nextPick(legal, pick, acting);
      if (n2.t === "commit") applyPickCommit(n2.play);
      else paint();
      return;
    }
    if (n.t === "target") {
      const match = n.options.find((o) => {
        if (o.t === "char") return o.p === p && o.l === l && o.s === s;
        if (o.t === "space") return o.l === l && o.s === s;
        return false;
      });
      if (match) {
        pick = { ...pick, targets: [...pick.targets, match] };
        const n2 = nextPick(legal, pick, acting);
        if (n2.t === "commit") applyPickCommit(n2.play);
        else paint();
      }
      return;
    }
    if (uid != null && pick.hand == null) {
      const moves = legal.filter((x) => x.play === "move" && x.unit === uid);
      if (moves.length) {
        pick = { ...emptyPick(), move: uid };
        paint();
      }
    }
    return;
  }
  if (act === "barrier") {
    const p = Number(t.dataset.p);
    const l = Number(t.dataset.l);
    const n = nextPick(legal, pick, acting);
    if (n.t === "target") {
      const match = n.options.find((o) => o.t === "barrier" && o.p === p && o.l === l);
      if (match) {
        pick = { ...pick, targets: [...pick.targets, match] };
        const n2 = nextPick(legal, pick, acting);
        if (n2.t === "commit") applyPickCommit(n2.play);
        else paint();
      }
    }
    return;
  }
  if (act === "choice") {
    const i = Number(t.dataset.i);
    pick = { ...pick, choices: [...pick.choices, i] };
    const n2 = nextPick(legal, pick, acting);
    if (n2.t === "commit") applyPickCommit(n2.play);
    else paint();
    return;
  }
  if (act === "undo-item") {
    const i = Number(t.dataset.i);
    plans[acting] = plans[acting].filter((_, j) => j !== i);
    pick = emptyPick();
    refreshLegal();
    paint();
  }
}

function confirmMulligan(mask: number): void {
  if (!game) return;
  game.mulligan(acting, mask);
  $("mulliganBar").hidden = true;
  nextMulliganOrPlan();
}

function startFromForm(): void {
  err("");
  mode = ($("modeSelect") as HTMLSelectElement).value as Mode;
  const aFile = ($("deckASelect") as HTMLSelectElement).value;
  const bFile = ($("deckBSelect") as HTMLSelectElement).value;
  const da = cat.decks.find((d) => d.file === aFile);
  const db = cat.decks.find((d) => d.file === bFile);
  if (!da || !db) {
    err("Pick two decks.");
    return;
  }
  deckJson = [deckPayload(da), deckPayload(db)];
  const seedRaw = ($("seedInput") as HTMLInputElement).value.trim();
  seed = seedRaw ? Number(seedRaw) : Math.floor(Math.random() * 1e9);
  if (!Number.isFinite(seed) || seed < 0) seed = 1;
  policies = [
    ($("policyASelect") as HTMLSelectElement).value as Policy,
    ($("policyBSelect") as HTMLSelectElement).value as Policy,
  ];
  showBotHand = ($("showBotHandToggle") as HTMLInputElement).checked;
  let side = ($("humanSideSelect") as HTMLSelectElement).value;
  if (side === "coin") side = seed % 2 === 0 ? "a" : "b";
  human = mode === "vs-bot" ? (side === "b" ? 1 : 0) : null;
  bootGame(new Game(seed, deckJson[0], deckJson[1]), { startedFrom: "new" });
}

function sideNames(): [string, string] {
  if (mode === "watch") return ["Bot A", "Bot B"];
  const rival = puzzleActive() ? "Opponent" : "Bot";
  if (mode === "vs-bot" && human != null) return human === 0 ? ["You", rival] : [rival, "You"];
  return ["Player A", "Player B"];
}

function bootGame(
  g: Game,
  opts?: {
    keepHistory?: boolean;
    startedFrom?: "new" | "position" | "replay";
    continueSession?: boolean;
    keepCoach?: boolean;
  },
): void {
  if (!opts?.continueSession) {
    maybeAbandon();
    outcomeSaved = false;
  }
  const deckInfo = opts?.continueSession && vsBot ? vsBot.deckInfo : readDeckInfo();
  g.setDeckInfo(deckInfo);
  stopRevealAuto();
  reveal = null;
  planAnimFrom = null;
  syncAutoBtn();
  $("revealBar").hidden = true;
  $("droppedNote").hidden = true;
  $("droppedNote").textContent = "";
  replayPlayback = null;
  $("replayRevealBar").hidden = true;
  pass = null;
  mulliganBits = 0;
  historyFrom = null;
  historyCursor = null;
  if (!opts?.keepHistory) gameHistory = [];
  game?.free();
  game = g;
  plans = [[], []];
  pick = emptyPick();
  undoSnap = null;
  watchPlaying = mode === "watch";
  watchGen += 1;
  bots = [null, null];
  botPlanWait = null;
  nextPlanGen();
  setBotThinking(false);
  if (mode === "watch") {
    bots = [
      workerBot(snapshotNow, policies[0], 0, seed + 11, deckInfo),
      workerBot(snapshotNow, policies[1], 1, seed + 29, deckInfo),
    ];
    human = null;
    bottom = 0;
    if (!opts?.continueSession) vsBot = null;
  } else if (puzzleActive()) {
    bottom = human ?? 0;
    vsBot = null;
  } else if (mode === "vs-bot") {
    const bp = (1 - (human ?? 0)) as 0 | 1;
    const pol = (
      opts?.continueSession && vsBot ? vsBot.botPolicy : ($("vsBotPolicy") as HTMLSelectElement).value
    ) as Policy;
    bots[bp] = workerBot(snapshotNow, pol, bp, seed + 17, deckInfo);
    bottom = (human ?? 0) as 0 | 1;
    if (!opts?.continueSession) {
      const humanSide: "a" | "b" = human === 1 ? "b" : "a";
      vsBot = {
        id: newGameId(),
        startedAt: new Date().toISOString(),
        humanSide,
        botSide: humanSide === "a" ? "b" : "a",
        botPolicy: pol,
        deckInfo,
        undoCount: 0,
        startedFrom: opts?.startedFrom ?? "new",
        showBotHandUsed: showBotHand,
        seed,
        uploadedFinished: false,
        abandonedSent: false,
        search: {
          cores: navigator.hardwareConcurrency || 1,
          isolated: !!window.crossOriginIsolated,
          plans: [],
        },
      };
    }
  } else {
    bottom = 0;
    if (!opts?.continueSession) vsBot = null;
  }
  hideAll();
  $("watchBar").hidden = mode !== "watch";
  $("showBotHandBtn").hidden = mode !== "vs-bot";
  if (!opts?.continueSession && !opts?.keepCoach && !puzzleActive()) {
    endReviewHold();
    resetCoachForGame({ mode, human, deckInfo });
  }
  syncHistoryBtn();
  syncBackToReview();
  nextMulliganOrPlan();
}

/** Plan one round from a puzzle position: no bot, no coach, nothing saved. */
function startPuzzle(g: Game, seat: 0 | 1): void {
  mode = "vs-bot";
  human = seat;
  showBotHand = false;
  bootGame(g);
}

/** Drop whatever game is on the table and everything that belongs to it. */
function leaveGame(): void {
  nextPlanGen();
  botPlanWait = null;
  setBotThinking(false);
  maybeAbandon();
  watchPlaying = false;
  historyFrom = null;
  historyCursor = null;
  endReviewHold();
  disposeCoach();
  if (puzzleActive()) {
    endPuzzle();
    stopRevealAuto();
    reveal = null;
    game?.free();
    game = null;
  }
}

function openRecord(rec: RecordJson): void {
  nextPlanGen();
  botPlanWait = null;
  setBotThinking(false);
  loadedRecord = rec;
  scrub = 0;
  gameHistory = rebuildHistoryFromRecord(rec);
  syncHistoryBtn();
  hideAll();
  $("replayScreen").hidden = false;
  const max = rec.rounds.length + 1;
  const range = $("roundScrubber") as HTMLInputElement;
  range.min = "0";
  range.max = String(max);
  range.value = "0";
  paintReplay();
}

function paintReplay(): void {
  if (!loadedRecord) return;
  replayPlayback = null;
  $("replayRevealBar").hidden = true;
  const rec = loadedRecord;
  $("scrubRound").textContent = String(scrub);
  const upto = Math.max(0, scrub - 1);
  const g = scrub === 0 ? Game.fromSnapshot(rec.start) : Game.fromRecord(JSON.stringify(rec), upto);
  // God view is intentional: replay is post-game review. Hands are not
  // rendered here — only the board and committed-plan counts.
  const view = JSON.parse(g.view(-1)) as GameView;
  headerView(view, "replay", version, null);
  $("replayStatus").textContent =
    scrub === 0 ? "Mulligan (round 0)" : `Start of round ${view.round || scrub}.`;
  const board = $("replayBoard");
  board.className = "lanes";
  paintBoard(board, view, {
    bottom: 0,
    highlights: [],
    ghosts: [],
    catalog: cat,
    animate: false,
  });
  const plansEl = $("replayPlans");
  const idx = scrub - 1;
  const playBtn = $("replayPlayRoundBtn") as HTMLButtonElement;
  if (idx >= 0 && rec.rounds[idx]) {
    const [a, b] = rec.rounds[idx];
    plansEl.textContent = `A planned ${a.length} play(s); B planned ${b.length} play(s).`;
    playBtn.hidden = false;
  } else {
    plansEl.textContent = "No committed plans at this step.";
    playBtn.hidden = true;
  }
  g.free();
}

function showReplayPlayback(): void {
  if (!replayPlayback) return;
  const hist = gameHistory[replayPlayback.roundIndex];
  if (!hist) return;
  const steps = hist.steps;
  const cursor: HistoryCursor = { roundIndex: replayPlayback.roundIndex, stepIndex: replayPlayback.i };
  const step = currentHistoryStep(gameHistory, cursor);
  $("replayRevealBar").hidden = false;
  $("replayRevealBanner").textContent = revealBannerText(steps, replayPlayback.i);
  $("replayStepLabel").textContent = step ? humanPlaces(step.label) : "End of round";
  $("replayStepCounter").textContent = steps.length ? `${replayPlayback.i + 1} / ${steps.length}` : "0 / 0";
  ($("replayRevealPrev") as HTMLButtonElement).disabled = atHistoryStart(gameHistory, cursor);
  ($("replayRevealNext") as HTMLButtonElement).disabled = atHistoryEnd(gameHistory, cursor);
  fillRoundSelect($("replayRoundSelect") as HTMLSelectElement, gameHistory, replayPlayback.roundIndex);
  const view = step?.view;
  if (view) {
    const prev = previousHistoryStep(gameHistory, cursor)?.view;
    headerView(view, "replay", version, null);
    freezeRevealOrderHeader(steps, view);
    const board = $("replayBoard");
    board.className = "lanes";
    paintBoard(board, view, {
      bottom: 0,
      highlights: [],
      ghosts: [],
      catalog: cat,
      prev,
      label: step.label,
      animate: true,
    });
  }
  fillStepList($("replayStepList"), steps, replayPlayback.i, hist.round);
}

function playBackReplayRound(): void {
  if (!loadedRecord) return;
  const idx = scrub - 1;
  if (idx < 0 || !gameHistory[idx]) return;
  replayPlayback = { roundIndex: idx, i: 0 };
  showReplayPlayback();
}

function replayRevealPrev(): void {
  if (!replayPlayback) return;
  const next = stepHistoryPrev(gameHistory, {
    roundIndex: replayPlayback.roundIndex,
    stepIndex: replayPlayback.i,
  });
  replayPlayback = { roundIndex: next.roundIndex, i: next.stepIndex };
  showReplayPlayback();
}

function replayRevealNext(): void {
  if (!replayPlayback) return;
  const next = stepHistoryNext(gameHistory, {
    roundIndex: replayPlayback.roundIndex,
    stepIndex: replayPlayback.i,
  });
  replayPlayback = { roundIndex: next.roundIndex, i: next.stepIndex };
  showReplayPlayback();
}

function replayRevealJump(i: number): void {
  if (!replayPlayback) return;
  const next = historyJumpStep(gameHistory, replayPlayback.roundIndex, i);
  replayPlayback = { roundIndex: next.roundIndex, i: next.stepIndex };
  showReplayPlayback();
}

function playFromHere(): void {
  if (!loadedRecord) return;
  mode = ($("branchModeSelect") as HTMLSelectElement).value as Mode;
  const rec = loadedRecord;
  const truncated: RecordJson = {
    ...rec,
    rounds: rec.rounds.slice(0, Math.max(0, scrub - 1)),
  };
  const g =
    scrub === 0 ? Game.fromSnapshot(rec.start) : Game.fromRecord(JSON.stringify(rec), Math.max(0, scrub - 1));
  loadedRecord = truncated;
  gameHistory = rebuildHistoryFromRecord(truncated);
  if (mode === "vs-bot") human = 0;
  bootGame(g, { keepHistory: true, startedFrom: "replay" });
}

function syncBackToReview(): void {
  const btn = $("backToReviewBtn") as HTMLButtonElement;
  btn.hidden = reviewHold == null;
}

function stashReview(): void {
  if (reviewHold || !game || !vsBot || human == null) return;
  reviewHold = {
    game,
    history: gameHistory,
    vsBot,
    human,
    bottom,
    seed,
    deckJson,
    policies,
    showBotHand,
    outcomeSaved,
    loadedRecord,
    scrollTop: $("outcomeScreen").scrollTop,
    undoSnap,
  };
  game = null;
}

function endReviewHold(): void {
  if (!reviewHold) return;
  try {
    reviewHold.game.free();
  } catch {
    /* already freed */
  }
  reviewHold = null;
  retryFloorRound = null;
  retryGradeRound = null;
}

function backToReview(): void {
  if (!reviewHold) return;
  stopRevealAuto();
  nextPlanGen();
  watchGen += 1;
  setBotThinking(false);
  hideCoachGrade();
  if (game) maybeAbandon();
  try {
    game?.free();
  } catch {
    /* */
  }
  const hold = reviewHold;
  reviewHold = null;
  retryFloorRound = null;
  retryGradeRound = null;
  game = hold.game;
  gameHistory = hold.history;
  vsBot = hold.vsBot;
  human = hold.human;
  bottom = hold.bottom;
  seed = hold.seed;
  deckJson = hold.deckJson;
  policies = hold.policies;
  showBotHand = hold.showBotHand;
  outcomeSaved = hold.outcomeSaved;
  loadedRecord = hold.loadedRecord;
  undoSnap = hold.undoSnap;
  reveal = null;
  historyFrom = null;
  historyCursor = null;
  bots = [null, null];
  botPlanWait = null;
  plans = [[], []];
  pick = emptyPick();
  showOutcome(god(), { persist: false });
  $("outcomeScreen").scrollTop = hold.scrollTop;
  showCoachPanel();
  syncHistoryBtn();
  syncBackToReview();
}

function playFromCoachRound(round: number): void {
  if (human == null) return;
  if (!reviewHold) {
    if (!game) return;
    stashReview();
  }
  const source = reviewHold;
  if (!source) return;
  cancelRetryGrade();
  const rec = JSON.parse(source.game.record()) as RecordJson;
  const idx = source.history.findIndex((h) => h.round === round);
  if (idx < 0) {
    if (!game && reviewHold) {
      game = reviewHold.game;
      gameHistory = reviewHold.history;
      vsBot = reviewHold.vsBot;
      outcomeSaved = reviewHold.outcomeSaved;
      loadedRecord = reviewHold.loadedRecord;
      undoSnap = reviewHold.undoSnap;
      reviewHold = null;
    }
    return;
  }
  const truncated: RecordJson = { ...rec, rounds: rec.rounds.slice(0, idx) };
  const g = Game.fromRecord(JSON.stringify(rec), idx);
  loadedRecord = truncated;
  gameHistory = rebuildHistoryFromRecord(truncated);
  retryFloorRound = round;
  retryGradeRound = round;
  mode = "vs-bot";
  const session = source.vsBot;
  ($("modeSelect") as HTMLSelectElement).value = "vs-bot";
  ($("deckInfoSelect") as HTMLSelectElement).value = session.deckInfo;
  ($("vsBotPolicy") as HTMLSelectElement).value = session.botPolicy;
  ($("humanSideSelect") as HTMLSelectElement).value = session.humanSide;
  human = source.human;
  bottom = source.bottom;
  seed = source.seed;
  deckJson = source.deckJson;
  policies = source.policies;
  showBotHand = source.showBotHand;
  bootGame(g, { keepHistory: true, startedFrom: "replay", keepCoach: true });
  mountCoachGrade("panel");
}

function bind(): void {
  $("modeSelect").addEventListener("change", () => syncModeFields());
  $("startBtn").addEventListener("click", startFromForm);
  $("loadBtn").addEventListener("click", () => $("loadInput").click());
  $("loadInput").addEventListener("change", async (ev) => {
    const f = (ev.target as HTMLInputElement).files?.[0];
    if (!f) return;
    const text = await f.text();
    const json: unknown = JSON.parse(text);
    if (isRecordJson(json)) openRecord(json);
    else if (isSnapshotJson(json)) {
      const m = ($("modeSelect") as HTMLSelectElement).value as Mode;
      mode = m;
      if (m === "vs-bot") {
        let side = ($("humanSideSelect") as HTMLSelectElement).value;
        if (side === "coin") side = seed % 2 === 0 ? "a" : "b";
        human = side === "b" ? 1 : 0;
      } else {
        human = null;
      }
      bootGame(Game.fromSnapshot(text), { startedFrom: "position" });
    } else err("Not a kestrel record or snapshot.");
    (ev.target as HTMLInputElement).value = "";
  });
  $("passCover").addEventListener("click", afterPass);
  $("keepAllBtn").addEventListener("click", () => confirmMulligan(0));
  $("mulliganConfirmBtn").addEventListener("click", () => confirmMulligan(mulliganBits));
  $("readyBtn").addEventListener("click", () => void commitReady(acting));
  $("clearPlanBtn").addEventListener("click", () => {
    plans[acting] = [];
    pick = emptyPick();
    refreshLegal();
    paint();
  });
  $("revealPrev").addEventListener("click", onRevealPrev);
  $("revealNext").addEventListener("click", onRevealNext);
  $("revealSkip").addEventListener("click", finishReveal);
  $("historyBackBtn").addEventListener("click", closeHistory);
  $("historyBtn").addEventListener("click", () => openHistory());
  $("outcomeHistoryBtn").addEventListener("click", () => openHistory());
  $("historyRoundSelect").addEventListener("change", () => {
    if (!viewingHistory()) return;
    historyCursor = historyJumpRound(gameHistory, Number(($("historyRoundSelect") as HTMLSelectElement).value));
    showHistoryStep();
  });
  $("stepList").addEventListener("click", (ev) => {
    const t = (ev.target as HTMLElement).closest("[data-step]") as HTMLElement | null;
    if (!t) return;
    onRevealJump(Number(t.dataset.step));
  });
  $("revealAuto").addEventListener("click", () => {
    if (!reveal) return;
    if (reveal.auto) {
      stopRevealAuto();
      return;
    }
    reveal.auto = true;
    syncAutoBtn();
    const tick = (): void => {
      if (!reveal?.auto) return;
      const steps = liveRevealSteps();
      if (reveal.i + 1 >= steps.length) {
        finishReveal();
        return;
      }
      revealNext();
      if (reveal?.auto) reveal.timer = window.setTimeout(tick, 400);
    };
    tick();
  });
  $("replayPlayRoundBtn").addEventListener("click", playBackReplayRound);
  $("replayRevealPrev").addEventListener("click", replayRevealPrev);
  $("replayRevealNext").addEventListener("click", replayRevealNext);
  $("replayRoundSelect").addEventListener("change", () => {
    if (!gameHistory.length) return;
    const i = Number(($("replayRoundSelect") as HTMLSelectElement).value);
    replayPlayback = { roundIndex: i, i: 0 };
    showReplayPlayback();
  });
  $("replayStepList").addEventListener("click", (ev) => {
    const t = (ev.target as HTMLElement).closest("[data-step]") as HTMLElement | null;
    if (!t) return;
    replayRevealJump(Number(t.dataset.step));
  });
  document.addEventListener("keydown", (ev) => {
    if (ev.key !== "ArrowLeft" && ev.key !== "ArrowRight") return;
    const target = ev.target as HTMLElement | null;
    if (target && /^(INPUT|TEXTAREA|SELECT)$/.test(target.tagName)) return;
    const rec = replayPlayback && !$("replayRevealBar").hidden;
    if (rec) {
      ev.preventDefault();
      if (ev.key === "ArrowLeft") replayRevealPrev();
      else replayRevealNext();
      return;
    }
    if ($("planPanel").hidden) return;
    if (ev.key === "ArrowRight" && !viewingHistory() && !reveal) return;
    if (ev.key === "ArrowLeft" && !viewingHistory() && !reveal && !canStepBackToLastRound()) return;
    ev.preventDefault();
    if (ev.key === "ArrowLeft") onRevealPrev();
    else onRevealNext();
  });
  $("watchStepBtn").addEventListener("click", () => {
    watchPlaying = false;
    watchGen += 1;
    void watchOneRound();
  });
  $("showBotHandBtn").addEventListener("click", () => {
    showBotHand = !showBotHand;
    markBotHandShown();
    $("showBotHandBtn").textContent = showBotHand ? "Hide bot hand" : "Show bot hand";
    if (viewingHistory()) showHistoryStep();
    else if (reveal) showRevealStep();
    else paint();
  });
  $("watchPlayBtn").addEventListener("click", () => {
    watchPlaying = true;
    watchGen += 1;
    void watchTick();
  });
  $("watchPauseBtn").addEventListener("click", () => {
    watchPlaying = false;
    watchGen += 1;
  });
  $("savePositionBtn").addEventListener("click", () => {
    if (!game) return;
    downloadJson(`kestrel-position-r${god().round}.json`, game.snapshot());
  });
  $("saveGameBtn").addEventListener("click", () => {
    if (!game) return;
    const rec = currentRecord();
    if (mode === "vs-bot" && vsBot) {
      const status = god().phase === "Over" ? "finished" : "abandoned";
      rec.meta = { ...rec.meta, sandbox: sandboxMetaFor(status) };
    }
    saveRecent(rec, `${mode} seed ${seed}`);
    downloadJson(`kestrel-game-${seed}.json`, JSON.stringify(rec));
  });
  $("saveGameOutcomeBtn").addEventListener("click", () => $("saveGameBtn").click());
  $("backToReviewBtn").addEventListener("click", () => backToReview());
  $("undoRoundBtn").addEventListener("click", () => {
    if (!undoSnap || !game) return;
    if (retryFloorRound != null) {
      const last = gameHistory[gameHistory.length - 1];
      if (!last || last.round < retryFloorRound) return;
    }
    let over = false;
    try {
      over = god().phase === "Over";
    } catch {
      over = false;
    }
    const undoneRound = gameHistory[gameHistory.length - 1]?.round;
    if (vsBot) {
      vsBot.undoCount += 1;
      if (over) {
        vsBot = {
          ...vsBot,
          id: newGameId(),
          uploadedFinished: false,
          abandonedSent: false,
          search: {
            cores: vsBot.search.cores,
            isolated: vsBot.search.isolated,
            plans: [],
          },
        };
        outcomeSaved = false;
      } else {
        const last = vsBot.search.plans[vsBot.search.plans.length - 1];
        if (last && last.round === undoneRound) vsBot.search.plans.pop();
      }
    }
    gameHistory = popLastRound(gameHistory);
    if (reviewHold && undoneRound != null && undoneRound === retryGradeRound) {
      cancelRetryGrade();
      forgetFindingGrade(undoneRound);
    } else if (!reviewHold && undoneRound != null) {
      undoCoachRound(undoneRound);
    }
    const rec = game.record();
    const n = (JSON.parse(rec) as RecordJson).rounds.length;
    bootGame(Game.fromRecord(rec, Math.max(0, n - 1)), { keepHistory: true, continueSession: true });
  });
  $("menuBtn").addEventListener("click", () => {
    leaveGame();
    hideAll();
    $("startScreen").hidden = false;
    paintDeckPreviews();
    fillRecent();
    headerView(null, "start", version, null);
  });
  $("outcomeMenuBtn").addEventListener("click", () => $("menuBtn").click());
  $("playFromHereBtn").addEventListener("click", playFromHere);
  initPuzzles({
    catalog: () => cat,
    leave: leaveGame,
    showList: () => {
      leaveGame();
      hideAll();
      $("puzzleScreen").hidden = false;
      headerView(null, "puzzles", version, null);
    },
    start: startPuzzle,
    play: (plan) => {
      plans[acting] = plan;
      void commitReady(acting);
    },
  });
  $("puzzleBackBtn").addEventListener("click", () => $("menuBtn").click());
  initCoachPanel({
    openHistory,
    playFromRound: playFromCoachRound,
    backToReview,
    catalog: () => cat,
    humanSeat: () => human,
    inRetry: () => reviewHold != null,
  });
  syncCoachToggle();
  $("replayBackBtn").addEventListener("click", () => $("menuBtn").click());
  $("roundScrubber").addEventListener("input", () => {
    scrub = Number(($("roundScrubber") as HTMLInputElement).value);
    paintReplay();
  });
  for (const b of document.querySelectorAll<HTMLButtonElement>(".mode-tabs button")) {
    b.addEventListener("click", () => {
      const sel = $("modeSelect") as HTMLSelectElement;
      sel.value = b.dataset.mode ?? "vs-bot";
      sel.dispatchEvent(new Event("change", { bubbles: true }));
    });
  }
  for (const id of ["deckASelect", "deckBSelect", "humanSideSelect"]) {
    $(id).addEventListener("change", paintDeckPreviews);
  }
  $("swapDecksBtn").addEventListener("click", () => {
    const a = $("deckASelect") as HTMLSelectElement;
    const b = $("deckBSelect") as HTMLSelectElement;
    [a.value, b.value] = [b.value, a.value];
    paintDeckPreviews();
  });
  $("table").addEventListener("click", onTableClick);
  $("planPanel").addEventListener("click", onTableClick);
  $("showBotHandToggle").addEventListener("change", () => {
    showBotHand = ($("showBotHandToggle") as HTMLInputElement).checked;
    markBotHandShown();
    if (viewingHistory()) showHistoryStep();
    else if (game) paint();
  });
  const artToggle = $("cardArtToggle") as HTMLInputElement;
  artToggle.checked = artEnabled();
  artToggle.addEventListener("change", () => {
    setArtEnabled(artToggle.checked);
    if (game) paint();
    if (!$("startScreen").hidden) {
      paintDeckPreviews();
      fillRecent();
    }
  });
  const onAnimToggle = (ev: Event): void => {
    const on = (ev.target as HTMLInputElement).checked;
    setAnimationsEnabled(on);
    syncAnimToggles();
    if (!on) {
      cancelBoardAnimations($("board"), $("fxLayer"));
      cancelBoardAnimations($("replayBoard"), $("replayFxLayer"));
    }
  };
  $("animToggle").addEventListener("change", onAnimToggle);
  $("animToggleLive").addEventListener("change", onAnimToggle);
  syncAnimToggles();
  initSoundControls();
  window.addEventListener("pagehide", (ev) => {
    maybeAbandon({ keepalive: true });
    // bfcache (`persisted`) freezes workers in place; killing them here
    // leaves a thinking bot hung when the page is restored.
    if (!ev.persisted) {
      disposeCoach();
      shutdownBotWorkers();
    }
  });
  document.body.appendChild($("cardTip"));
  document.addEventListener(
    "error",
    (ev) => {
      const t = ev.target;
      if (!(t instanceof HTMLImageElement) || !t.classList.contains("card-art")) return;
      const id = t.dataset.artId;
      if (id) markArtFailed(id);
      t.closest(".has-art")?.classList.remove("has-art");
      const tip = $("cardTip");
      const inTip = tip.contains(t);
      t.remove();
      if (inTip && !tip.hidden) layoutTip(tip);
    },
    true,
  );
  let tipAnchor: HTMLElement | null = null;
  /** The side panel's middle, when the panel stands beside the board. */
  const dockSpot = (): DOMRect | null => {
    const r = $("planMain").getBoundingClientRect();
    return r.width >= 180 && r.left > window.innerWidth / 2 ? r : null;
  };
  const layoutTip = (tip: HTMLElement): void => {
    if (!tipAnchor) return;
    const pad = 8;
    if (!tipAnchor.isConnected) {
      // The click that placed the tip may have repainted its card.
      const uid = tipAnchor.dataset.uid;
      const again = uid ? document.querySelector<HTMLElement>(`#table [data-uid="${uid}"][data-text]`) : null;
      if (!again) return placeTip(null);
      tipAnchor = again;
    }
    const r = tipAnchor.getBoundingClientRect();
    const tw = tip.offsetWidth;
    const th = tip.offsetHeight;
    let left = r.left;
    let top = r.bottom + 6;
    const panel = dockSpot();
    if (panel && document.querySelector("#board .highlight")) {
      // Legal targets are lit up: keep the whole board clickable and readable.
      tip.classList.add("docked");
      tip.style.left = `${Math.round(panel.left)}px`;
      tip.style.top = `${Math.round(Math.max(pad, panel.bottom - tip.offsetHeight))}px`;
      tip.style.width = `${Math.round(panel.width)}px`;
      return;
    }
    tip.classList.remove("docked");
    tip.style.width = "";
    if (tipAnchor.closest("#board, .deck-hero")) {
      // Beside the unit, so the lane it fights in stays visible.
      left = r.right + 10;
      if (left + tw > window.innerWidth - pad) left = r.left - tw - 10;
      top = r.top + r.height / 2 - th / 2;
    } else if (top + th > window.innerHeight - pad) top = r.top - th - 10;
    if (top < pad) top = pad;
    if (left + tw > window.innerWidth - pad) left = window.innerWidth - pad - tw;
    if (left < pad) left = pad;
    if (top + th > window.innerHeight - pad) top = Math.max(pad, window.innerHeight - pad - th);
    tip.style.left = `${Math.round(left)}px`;
    tip.style.top = `${Math.round(top)}px`;
  };
  const placeTip = (t: HTMLElement | null): void => {
    const tip = $("cardTip");
    if (!t || !t.dataset.text) {
      tipAnchor = null;
      tip.hidden = true;
      tip.replaceChildren();
      return;
    }
    const kind = t.dataset.kind ?? "";
    const align = normalizeAlignment(t.dataset.alignment);
    const tipStats = t.dataset.tipStats ?? "";
    const tipTemp = t.dataset.tipTemp ?? "";
    const silenced = t.dataset.silenced === "true";
    const notes = t.dataset.tipNotes ?? "";
    const key = `${notes}:${t.dataset.cardId ?? ""}:${t.dataset.text}:${tipStats}:${tipTemp}:${kind}:${align}:${silenced}`;
    const same = !tip.hidden && tip.dataset.tipKey === key;
    tipAnchor = t;
    tip.hidden = false;
    if (!same) {
      tip.dataset.tipKey = key;
      const art = artImgHtml(t.dataset.cardId ?? "", "tip-art");
      const cardName = t.dataset.cardName ?? "";
      const nameBlock = cardName ? `<div class="tip-name">${esc(cardName)}</div>` : "";
      const header =
        kind && align
          ? `<div class="tip-header"><span class="tip-kind">${esc(kindTitle(kind))}</span><span class="tip-align-band align-${esc(align)}">${esc(alignmentTitle(align))}</span></div>`
          : "";
      const tempBlock = tipTemp
        ? `<div class="tip-temp-block"><strong>Temporary card</strong><br>${esc(tipTemp)}</div>`
        : "";
      const cardNames = cat.cards.map((c) => c.name);
      const body = formatCardText(t.dataset.text ?? "", { selfName: cardName || undefined, cardNames });
      const textClass = silenced ? "tip-text silenced" : "tip-text";
      const silencedNote = silenced ? `<div class="tip-abilities-removed">Abilities removed</div>` : "";
      const statsBlock = tipStats ? `<div class="tip-stats">${esc(tipStats)}</div>` : "";
      const notesBlock = notes ? `<div class="tip-notes">${esc(notes)}</div>` : "";
      tip.innerHTML = `${art}${nameBlock}${header}${tempBlock}<div class="${textClass}">${body}</div>${silencedNote}${notesBlock}${statsBlock}`;
      const img = tip.querySelector("img.card-art");
      if (img) {
        img.addEventListener("load", () => layoutTip(tip));
      }
    }
    layoutTip(tip);
  };
  const tipFor = (ev: Event): HTMLElement | null => (ev.target as HTMLElement).closest<HTMLElement>("[data-text]");
  // By touch these fire as echoes of a tap; the click handler below decides instead.
  document.addEventListener("mouseover", (ev) => {
    if (!lastPointerWasTouch() && !document.body.classList.contains("dragging")) placeTip(tipFor(ev));
  });
  document.addEventListener("focusin", (ev) => {
    if (!lastPointerWasTouch()) placeTip(tipFor(ev));
  });
  document.addEventListener("click", (ev) => {
    const t = tipFor(ev);
    const played = quietTap;
    quietTap = false;
    if (!lastPointerWasTouch()) {
      if (t && !played) placeTip(t);
      return;
    }
    // A tap that plays or aims keeps the board clear. Any other tap reads the card.
    const aiming = document.querySelector("#board .highlight") != null;
    const mulligan = !$("mulliganBar").hidden && t?.dataset.act === "hand";
    placeTip(played || mulligan || (aiming && !dockSpot()) ? null : t);
  });
  initGestures($("table"), { canDrag, pickUp, drop: dropPick, read: placeTip });
}

function syncModeFields(): void {
  const m = ($("modeSelect") as HTMLSelectElement).value;
  $("watchFields").hidden = m !== "watch";
  $("vsBotFields").hidden = m !== "vs-bot";
  const showDeckInfo = m === "watch" || m === "vs-bot";
  $("deckInfoLabel").hidden = !showDeckInfo;
  ($("deckInfoSelect") as HTMLElement).hidden = !showDeckInfo;
  syncDeckInfoLabels();
  $("showBotHandLabel").hidden = m !== "vs-bot";
  for (const b of document.querySelectorAll<HTMLButtonElement>(".mode-tabs button")) {
    b.setAttribute("aria-pressed", String(b.dataset.mode === m));
  }
  paintDeckPreviews();
}

async function main(): Promise<void> {
  await init();
  cat = JSON.parse(catalogFn()) as Catalog;
  initAlignments(cat.cards);
  version = versionFn();
  fillDecks();
  initDeckPicker(cat);
  fillPolicies();
  fillRecent();
  bind();
  syncAnimToggles();
  syncCoachToggle();
  syncModeFields();
  syncHistoryBtn();
  headerView(null, "start", version, null);
  expose();
  void retryQueuedUploads();
  void backfillRecentGames((record) => {
    try {
      return replayRecord(record);
    } catch {
      return { over: false, outcome: null };
    }
  }, version);
}

void main();
