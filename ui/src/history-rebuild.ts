import { Game } from "../pkg/kestrel_wasm.js";
import { withRevealStart, type HistoryRound } from "./history.ts";
import type { GameView, RecordJson, ResolveResult } from "./types.ts";

/** Re-resolve each committed round from the record. `resolve` is deterministic. */
export function rebuildHistoryFromRecord(rec: RecordJson): HistoryRound[] {
  const out: HistoryRound[] = [];
  const json = JSON.stringify(rec);
  for (let i = 0; i < rec.rounds.length; i++) {
    const g = Game.fromRecord(json, i);
    try {
      const start = g.snapshot();
      const view = JSON.parse(g.view(-1)) as GameView;
      const [a, b] = rec.rounds[i]!;
      const resolved = JSON.parse(g.resolve(JSON.stringify(a), JSON.stringify(b))) as ResolveResult;
      const result = withRevealStart(view, [a, b], resolved);
      out.push({
        round: view.round || i + 1,
        start,
        plans: [a, b],
        accepted: result.accepted,
        steps: result.steps,
      });
    } finally {
      g.free();
    }
  }
  return out;
}
