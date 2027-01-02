declare module "../pkg/kestrel_wasm.js" {
  export default function init(module?: unknown): Promise<unknown>;
  export class Game {
    constructor(seed: number | bigint | string, deckA: string, deckB: string);
    static fromSnapshot(json: string): Game;
    static fromRecord(json: string, uptoRounds: number): Game;
    snapshot(): string;
    record(): string;
    clone(): Game;
    free(): void;
    view(viewer: number): string;
    planView(p: number, planJson: string, viewer: number): string;
    mulligan(p: number, mask: number): void;
    legalPlays(p: number, planSoFarJson: string): string;
    planManaLeft(p: number, planJson: string): number;
    validate(p: number, planJson: string): number;
    resolve(planAJson: string, planBJson: string): string;
    botPlan(policy: string, p: number, seed: number | bigint | string): string;
    botMulligan(policy: string, p: number, seed: number | bigint | string): number;
    lastSearchDecision(): string;
    setDeckInfo(mode: "open" | "closed"): void;
    deckInfo(): "open" | "closed";
    coachCandidates(p: number, seed: number | bigint | string): string;
    coachSamples(
      p: number,
      plansJson: string,
      seed: number | bigint | string,
      first: number,
      count: number,
      horizon: number,
      full: boolean,
    ): string;
  }
  export class Puzzles {
    constructor(text: string);
    free(): void;
    list(): string;
    game(id: string): Game;
    check(id: string, planJson: string): string;
    replyGame(id: string, i: number): Game;
    replyPlan(id: string, i: number): string;
  }
  export function catalog(): string;
  export function version(): string;
  export function botPolicies(): string;
  export function strongestOpts(): string;
  export function setSearchPar(helpers: number, large: boolean, enabled: boolean): void;
  export function setSearchTop2(top2: boolean): void;
  export function setSearchSkipTop2(skip: boolean): void;
  export function setSearchOppm(percent: number): void;
  export function setSearchOmown(on: number): void;
  export function setSearchLean(on: number): void;
  export function setParHooks(
    begin: Function,
    start: Function,
    wait: Function,
    stealNext: Function,
    writeResult: Function,
    omXfer: Function,
  ): void;
  export function parSetWorlds(bytes: Uint8Array): void;
  export function parLoadJobs(bytes: Uint8Array): number;
  export function parLoadLeafJobs(bytes: Uint8Array): number;
  export function parLoadOppJobs(bytes: Uint8Array): number;
  export function parScoreOneLeaf(i: number): Float32Array;
  export function parScoreOneOpp(i: number): Uint8Array;
  export function parScoreRange(start: number, end: number): Float32Array;
  export function parTakeBatchStats(): string;
}
