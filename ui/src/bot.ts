import type { Game } from "../pkg/kestrel_wasm.js";
import type { GameView, Plan } from "./types.ts";

/** Plug-in bot: later an out-of-process bot can implement this without touching the rest. */
export interface Bot {
  mulligan(view: GameView): Promise<number>;
  plan(view: GameView): Promise<Plan>;
}

export function wasmBot(game: Game, policy: string, player: 0 | 1, seedBase: number): Bot {
  let n = 0;
  const nextSeed = (): number => {
    n += 1;
    return (seedBase + n * 1_000_003) >>> 0;
  };
  return {
    async mulligan(_view: GameView): Promise<number> {
      return game.botMulligan(policy, player, nextSeed());
    },
    async plan(_view: GameView): Promise<Plan> {
      return JSON.parse(game.botPlan(policy, player, nextSeed())) as Plan;
    },
  };
}
