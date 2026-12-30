import init, {
  parLoadJobs,
  parLoadLeafJobs,
  parLoadOppJobs,
  parScoreOneLeaf,
  parScoreOneOpp,
  parScoreRange,
  parSetWorlds,
} from "../pkg/kestrel_wasm.js";
import {
  HEADER_INTS,
  OFF,
  OM_SLOT,
  omPayloadStart,
  stealLoop,
  stealLoopLeaves,
  stealLoopOm,
} from "./par.ts";

type InitMsg = { type: "init"; module: WebAssembly.Module };
type WorldsMsg = {
  type: "worlds";
  bytes: ArrayBuffer;
  handshake?: SharedArrayBuffer;
  hang?: boolean;
  fail?: boolean;
};
type JobsMsg = {
  type: "jobs";
  sab: SharedArrayBuffer;
  jobs: ArrayBuffer;
  hang?: boolean;
  fail?: boolean;
};
type DieMsg = { type: "die" };
type Msg = InitMsg | WorldsMsg | JobsMsg | DieMsg;

const HS_REMAINING = 0;
const HS_DONE = 1;
const HS_ERROR = 2;

const workerScope = self as unknown as {
  onmessage: ((ev: MessageEvent<Msg>) => void) | null;
  postMessage: (msg: unknown) => void;
};

let ready = false;
let chain: Promise<void> = Promise.resolve();

function ackWorlds(handshake?: SharedArrayBuffer): void {
  if (!handshake) return;
  const ia = new Int32Array(handshake);
  if (Atomics.sub(ia, HS_REMAINING, 1) === 1) {
    Atomics.store(ia, HS_DONE, 1);
    Atomics.notify(ia, HS_DONE);
  }
}

function failWorlds(handshake?: SharedArrayBuffer): void {
  if (!handshake) return;
  const ia = new Int32Array(handshake);
  Atomics.store(ia, HS_ERROR, 1);
  Atomics.store(ia, HS_DONE, 1);
  Atomics.notify(ia, HS_DONE);
}

function failJobs(sab: SharedArrayBuffer): void {
  const ia = new Int32Array(sab, 0, HEADER_INTS);
  Atomics.store(ia, OFF.error, 1);
  Atomics.store(ia, OFF.die, 1);
  Atomics.store(ia, OFF.done, 1);
  Atomics.notify(ia, OFF.done);
}

workerScope.onmessage = (ev: MessageEvent<Msg>) => {
  const msg = ev.data;
  chain = chain.then(async () => {
    try {
      if (msg.type === "init") {
        await init({ module_or_path: msg.module });
        ready = true;
        workerScope.postMessage({
          type: "ready",
          isolated: !!(self as unknown as { crossOriginIsolated?: boolean }).crossOriginIsolated,
          hasSab: typeof SharedArrayBuffer !== "undefined",
        });
        return;
      }
      if (!ready) throw new Error("helper not init");
      if (msg.type === "worlds") {
        if (msg.hang) {
          await new Promise<void>(() => {
            /* test hook: never ack the worlds handshake */
          });
        }
        if (msg.fail) throw new Error("test fail worlds");
        parSetWorlds(new Uint8Array(msg.bytes));
        ackWorlds(msg.handshake);
        workerScope.postMessage({ type: "worlds-ok" });
        return;
      }
      if (msg.type === "die") {
        return;
      }
      if (msg.type === "jobs") {
        const ia = new Int32Array(msg.sab, 0, HEADER_INTS);
        const n = ia[OFF.nJobs] ?? 0;
        const results = new Float32Array(msg.sab, HEADER_INTS * 4, n);
        const filled = new Uint8Array(msg.sab, HEADER_INTS * 4 + n * 4, n);
        const jobU8 = new Uint8Array(msg.jobs);
        const isLeaf =
          jobU8.length >= 4 &&
          jobU8[0] === 0x4b &&
          jobU8[1] === 0x4c &&
          jobU8[2] === 0x4a &&
          jobU8[3] === 0x31;
        const isOm =
          jobU8.length >= 4 &&
          jobU8[0] === 0x4b &&
          jobU8[1] === 0x4f &&
          jobU8[2] === 0x4d &&
          jobU8[3] === 0x31;
        if (isOm && msg.hang) {
          await new Promise<void>(() => {
            /* test hook: never finish the opponent-model batch */
          });
        }
        if (isOm && msg.fail) throw new Error("test fail om");
        if (isLeaf) {
          parLoadLeafJobs(jobU8);
          stealLoopLeaves(
            ia,
            (i) => parScoreOneLeaf(i),
            (idx, v) => {
              results[idx] = v;
              filled[idx] = 1;
            },
          );
        } else if (isOm) {
          parLoadOppJobs(jobU8);
          const payload = new Uint8Array(msg.sab, omPayloadStart(n), n * OM_SLOT);
          stealLoopOm(
            ia,
            payload,
            OM_SLOT,
            (i) => parScoreOneOpp(i),
            (idx, v) => {
              results[idx] = v;
              filled[idx] = 1;
            },
          );
        } else {
          parLoadJobs(jobU8);
          stealLoop(
            ia,
            (start, end) => parScoreRange(start, end),
            (i, v) => {
              results[i] = v;
              filled[i] = 1;
            },
          );
        }
      }
    } catch (e) {
      if (msg.type === "jobs") {
        try {
          failJobs(msg.sab);
        } catch {
          /* sab gone */
        }
      }
      if (msg.type === "worlds") {
        try {
          failWorlds(msg.handshake);
        } catch {
          /* handshake gone */
        }
      }
      workerScope.postMessage({
        type: "error",
        error: e instanceof Error ? e.message : String(e),
      });
    }
  });
};
