import init, { Game } from "../pkg/kestrel_wasm.js";

type InitMsg = { type: "init"; module: WebAssembly.Module; failInit?: boolean };
type CandidatesMsg = {
  type: "candidates";
  id: number;
  snapshot: string;
  p: number;
  seed: string;
  deckInfo: "open" | "closed";
  fail?: boolean;
};
type SamplesMsg = {
  type: "samples";
  id: number;
  snapshot: string;
  p: number;
  plansJson: string;
  seed: string;
  first: number;
  count: number;
  horizon: number;
  full: boolean;
  deckInfo: "open" | "closed";
  fail?: boolean;
};
type Msg = InitMsg | CandidatesMsg | SamplesMsg;

const workerScope = self as unknown as {
  onmessage: ((ev: MessageEvent<Msg>) => void) | null;
  postMessage: (msg: unknown) => void;
};

let ready = false;
let chain: Promise<void> = Promise.resolve();

workerScope.onmessage = (ev: MessageEvent<Msg>) => {
  const msg = ev.data;
  chain = chain.then(async () => {
    try {
      if (msg.type === "init") {
        if (msg.failInit) throw new Error("test fail init");
        await init({ module_or_path: msg.module });
        ready = true;
        workerScope.postMessage({ type: "ready" });
        return;
      }
      if (!ready) throw new Error("coach helper not init");
      if (msg.fail) throw new Error("test fail chunk");
      const game = Game.fromSnapshot(msg.snapshot);
      try {
        game.setDeckInfo(msg.deckInfo);
        if (msg.type === "candidates") {
          const json = game.coachCandidates(msg.p, msg.seed);
          workerScope.postMessage({ id: msg.id, ok: true, kind: "candidates", json });
        } else {
          const json = game.coachSamples(
            msg.p,
            msg.plansJson,
            msg.seed,
            msg.first,
            msg.count,
            msg.horizon,
            msg.full,
          );
          workerScope.postMessage({ id: msg.id, ok: true, kind: "samples", json });
        }
      } finally {
        game.free();
      }
    } catch (e) {
      if (msg.type === "init") {
        workerScope.postMessage({
          type: "error",
          error: e instanceof Error ? e.message : String(e),
        });
        return;
      }
      workerScope.postMessage({
        id: (msg as CandidatesMsg | SamplesMsg).id,
        ok: false,
        error: e instanceof Error ? e.message : String(e),
      });
    }
  });
};
