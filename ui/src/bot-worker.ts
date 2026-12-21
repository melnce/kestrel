import init, { Game } from "../pkg/kestrel_wasm.js";

type BotRequest = {
  id: number;
  kind: "plan" | "mulligan";
  snapshot: string;
  policy: string;
  player: number;
  seed: number;
  deckInfo: "open" | "closed";
};

type BotResponse =
  | { id: number; ok: true; kind: "plan"; plan: string }
  | { id: number; ok: true; kind: "mulligan"; mask: number }
  | { id: number; ok: false; error: string };

let ready: Promise<void> | null = null;

function ensureWasm(): Promise<void> {
  if (!ready) {
    ready = init().then(() => undefined);
  }
  return ready;
}

const workerScope = self as unknown as {
  onmessage: ((ev: MessageEvent<BotRequest>) => void) | null;
  postMessage: (msg: BotResponse) => void;
};

workerScope.onmessage = (ev: MessageEvent<BotRequest>) => {
  const req = ev.data;
  void (async () => {
    try {
      await ensureWasm();
      const game = Game.fromSnapshot(req.snapshot);
      game.setDeckInfo(req.deckInfo);
      try {
        if (req.kind === "mulligan") {
          const mask = game.botMulligan(req.policy, req.player, req.seed);
          workerScope.postMessage({ id: req.id, ok: true, kind: "mulligan", mask });
        } else {
          const plan = game.botPlan(req.policy, req.player, req.seed);
          workerScope.postMessage({ id: req.id, ok: true, kind: "plan", plan });
        }
      } finally {
        game.free();
      }
    } catch (e) {
      workerScope.postMessage({
        id: req.id,
        ok: false,
        error: e instanceof Error ? e.message : String(e),
      });
    }
  })();
};
