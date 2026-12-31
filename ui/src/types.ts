export type Mode = "hotseat" | "watch" | "vs-bot";
export type Policy = "strongest" | "random" | "eager" | "matrix" | "greedy";

export type BotPolicyInfo = { id: Policy; description: string };
export type HumanSide = "a" | "b" | "coin";

export type Target =
  | { t: "char"; p: number; l: number; s: number }
  | { t: "barrier"; p: number; l: number }
  | { t: "space"; l: number; s: number };

export type Play =
  | { play: "unit"; hand: number; l: number; s: number; targets: Target[]; choices: number[] }
  | { play: "spell"; hand: number; targets: Target[]; choices: number[] }
  | { play: "move"; unit: number; l: number; s: number };

export type Plan = Play[];

export type Traits = {
  firstStrike?: boolean;
  doubleAttack?: boolean;
  trample?: boolean;
  deathtouch?: boolean;
  defender?: boolean;
  shield?: boolean;
  rebirth?: boolean;
  movable?: boolean;
  stun?: boolean;
  snipe?: number | null;
  temporary?: boolean;
};

export type CardView = {
  uid: number | null;
  id: string;
  name: string;
  kind: string;
  cost: number;
  printedCost?: number;
  costDelta?: number;
  power: number;
  health: number;
  basePower?: number;
  baseHealth?: number;
  alignment?: string;
  legendary?: boolean;
  token?: boolean;
  text: string;
  traits: Traits;
  temporary?: boolean;
  discardBeforeCombat?: number | null;
  silenced?: boolean;
};

export type UnitView = {
  uid: number;
  id: string;
  name: string;
  power: number;
  health: number;
  basePower?: number;
  baseHealth?: number;
  damage: number;
  remaining: number;
  traits: Traits;
  owner: number;
  movedThisRound: boolean;
  moveUsed?: boolean;
  text: string;
  silenced?: boolean;
};

export type BarrierView = { hp: number; max: number; respawned: boolean; shield: boolean };

export type PlayerView = {
  mana: number;
  maxMana: number;
  destroyed: number;
  fatigue: number;
  legendary: string;
  hand: CardView[] | { count: number };
  deckCount: number;
  deck: string[] | null;
  graveyard: string[];
  barriers: BarrierView[];
  emblems: { id: string; untilEndOfRound: boolean }[];
  mulliganed: boolean;
};

export type LocView = {
  id?: string;
  name?: string;
  text?: string;
  revealed: boolean;
  ruined?: boolean;
  usedUp?: boolean;
  /** Per-player firstOnly fired for [A, B]. */
  usedBy?: [boolean, boolean];
};

export type GameView = {
  round: number;
  priority: number;
  phase: "Mulligan" | "Plan" | "Over";
  outcome: null | "draw" | { win: number };
  viewer: number;
  players: [PlayerView, PlayerView];
  board: [[(UnitView | null)[], (UnitView | null)[], (UnitView | null)[]], [(UnitView | null)[], (UnitView | null)[], (UnitView | null)[]]];
  locations: LocView[];
  movesThisGame: [number, number];
  /** [player][location][space] — bools only, no card identity. */
  faceDown?: boolean[][][];
};

export type StepView = { label: string; view: GameView };

export type ResolveResult = { accepted: [number, number]; steps: StepView[] };

export type CatalogCard = {
  id: string;
  name: string;
  kind: string;
  cost: number;
  power: number;
  health: number;
  alignment: string;
  legendary: boolean;
  token: boolean;
  text: string;
  traits: Traits;
  gameStart?: string | null;
  legendaryPower?: string | null;
};

export type CatalogLoc = { id: string; name: string; text: string };

export type CatalogDeck = {
  file: string;
  name: string;
  legendary: string;
  cards: string[];
  /** True for community lists under `decks/meta/`. */
  meta: boolean;
  /** True for Christmas Clash lists under `decks/clash/` (sandbox picker only). */
  clash: boolean;
  /** True for the owner's own lists under `decks/mine/`. */
  mine: boolean;
};

export type Catalog = {
  cards: CatalogCard[];
  locations: CatalogLoc[];
  decks: CatalogDeck[];
  unsupported: { id: string; reason: string }[];
  version: string;
};

export type RecordJson = {
  version: number;
  start: string;
  mulligans: [number, number];
  rounds: [Plan, Plan][];
  meta: Record<string, unknown>;
};

export function isRecordJson(v: unknown): v is RecordJson {
  if (!v || typeof v !== "object") return false;
  const o = v as Record<string, unknown>;
  return typeof o.start === "string" && Array.isArray(o.mulligans) && Array.isArray(o.rounds);
}

export function isSnapshotJson(v: unknown): boolean {
  if (!v || typeof v !== "object") return false;
  const o = v as Record<string, unknown>;
  return Array.isArray(o.cards) && Array.isArray(o.locations) && typeof o.state === "object";
}

export function handCards(hand: PlayerView["hand"]): CardView[] {
  return Array.isArray(hand) ? hand : [];
}

export function handCount(hand: PlayerView["hand"]): number {
  return Array.isArray(hand) ? hand.length : hand.count;
}

export function traitBadges(t: Traits | undefined): string[] {
  if (!t) return [];
  const out: string[] = [];
  if (t.firstStrike) out.push("First Strike");
  if (t.doubleAttack) out.push("Double Attack");
  if (t.trample) out.push("Trample");
  if (t.deathtouch) out.push("Deathtouch");
  if (t.defender) out.push("Defender");
  if (t.shield) out.push("Shield");
  if (t.rebirth) out.push("Rebirth");
  if (t.movable) out.push("Move");
  if (t.stun) out.push("Stun");
  if (t.snipe) out.push(`Snipe ${t.snipe}`);
  if (t.temporary) out.push("Temporary");
  return out;
}

export function playHandUid(p: Play): number | null {
  if (p.play === "unit" || p.play === "spell") return p.hand;
  return null;
}
