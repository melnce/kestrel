/** Game sounds, synthesised in the browser. No audio files, no game logic. */

import type { BoardEvent } from "./anim.ts";

export const SOUND_STORAGE_KEY = "kestrel.sound";
export const VOLUME_STORAGE_KEY = "kestrel.volume";
const DEFAULT_VOLUME = 70;
/** Leftovers of the previous step fade this fast, so quick Next clicks never pile up. */
const CUT_S = 0.03;

export type Cue =
  | { kind: "flip" | "summon" | "death" | "heal" | "break" }
  | { kind: "hit" | "barrier"; amount: number };

export type ResultSound = "win" | "lose" | "draw";

function readPref(key: string): string | null {
  try {
    return localStorage.getItem(key);
  } catch {
    return null;
  }
}

function writePref(key: string, value: string): void {
  try {
    localStorage.setItem(key, value);
  } catch {
    /* quota / private mode */
  }
}

export function soundEnabled(): boolean {
  return readPref(SOUND_STORAGE_KEY) !== "0";
}

/** 0 to 100. */
export function soundVolume(): number {
  const raw = readPref(VOLUME_STORAGE_KEY);
  const v = raw == null ? DEFAULT_VOLUME : Number(raw);
  return Number.isFinite(v) ? Math.min(100, Math.max(0, v)) : DEFAULT_VOLUME;
}

export function setSoundEnabled(on: boolean): void {
  writePref(SOUND_STORAGE_KEY, on ? "1" : "0");
  if (!on) stopSounds();
}

export function setSoundVolume(v: number): void {
  writePref(VOLUME_STORAGE_KEY, String(Math.round(v)));
  if (ctx && master) master.gain.setTargetAtTime(masterGain(), ctx.currentTime, 0.01);
}

/** What one step sounds like: one cue per kind, the hardest hit wins. */
export function cuesFor(events: BoardEvent[]): Cue[] {
  const kinds = new Set<"flip" | "summon" | "death" | "heal" | "break">();
  let hit = 0;
  let barrier = 0;
  for (const e of events) {
    if (e.kind === "flip" || e.kind === "summon") kinds.add(e.kind);
    else if (e.kind === "death") {
      kinds.add("death");
      hit = Math.max(hit, e.lost);
    } else if (e.kind === "health") {
      if (e.delta < 0) hit = Math.max(hit, -e.delta);
      else kinds.add("heal");
    } else if (e.delta < 0) {
      if (e.broken) kinds.add("break");
      else barrier = Math.max(barrier, -e.delta);
    } else if (e.delta > 0) kinds.add("heal");
  }
  const out: Cue[] = [...kinds].map((kind) => ({ kind }));
  if (hit > 0) out.push({ kind: "hit", amount: hit });
  if (barrier > 0) out.push({ kind: "barrier", amount: barrier });
  return out;
}

let ctx: AudioContext | null = null;
let master: GainNode | null = null;
let noise: AudioBuffer | null = null;
/** Everything the current step is playing. */
let bus: GainNode | null = null;

/** Hearing is not linear: squaring makes the slider feel even. */
function masterGain(): number {
  return (soundVolume() / 100) ** 2;
}

function audio(): AudioContext | null {
  if (ctx) return ctx;
  if (typeof AudioContext === "undefined") return null;
  try {
    ctx = new AudioContext();
  } catch {
    return null;
  }
  const limiter = ctx.createDynamicsCompressor();
  master = ctx.createGain();
  master.gain.value = masterGain();
  master.connect(limiter);
  limiter.connect(ctx.destination);
  noise = ctx.createBuffer(1, ctx.sampleRate, ctx.sampleRate);
  const data = noise.getChannelData(0);
  for (let i = 0; i < data.length; i++) data[i] = Math.random() * 2 - 1;
  return ctx;
}

/** Browsers keep audio locked until the first tap or key. */
export function initSound(): void {
  const unlock = (): void => {
    if (!soundEnabled()) return;
    const c = audio();
    if (c?.state === "suspended") void c.resume().catch(() => undefined);
  };
  // Touch only counts as a gesture on release, a mouse already on press.
  for (const type of ["pointerdown", "pointerup", "keydown"]) {
    window.addEventListener(type, unlock, { capture: true, passive: true });
  }
}

export function stopSounds(): void {
  if (!ctx || !bus) return;
  const old = bus;
  bus = null;
  old.gain.setTargetAtTime(0, ctx.currentTime, CUT_S / 3);
  window.setTimeout(() => old.disconnect(), CUT_S * 1000 + 50);
}

function freshBus(): { c: AudioContext; out: GainNode } | null {
  if (!soundEnabled() || soundVolume() === 0) return null;
  const c = audio();
  // Still locked: a sound queued now would come out late, at the first tap.
  if (!c || !master || c.state !== "running") return null;
  stopSounds();
  bus = c.createGain();
  bus.connect(master);
  return { c, out: bus };
}

type Voice = { at: number; dur: number; gain: number; attack?: number };

function envelope(c: AudioContext, out: AudioNode, v: Voice): GainNode {
  const g = c.createGain();
  const attack = v.attack ?? 0.004;
  g.gain.setValueAtTime(0.0001, v.at);
  g.gain.exponentialRampToValueAtTime(v.gain, v.at + attack);
  g.gain.exponentialRampToValueAtTime(0.0001, v.at + v.dur);
  g.connect(out);
  return g;
}

function tone(
  c: AudioContext,
  out: AudioNode,
  v: Voice & { from: number; to?: number; type?: OscillatorType },
): void {
  const osc = c.createOscillator();
  osc.type = v.type ?? "sine";
  osc.frequency.setValueAtTime(v.from, v.at);
  if (v.to) osc.frequency.exponentialRampToValueAtTime(v.to, v.at + v.dur);
  osc.connect(envelope(c, out, v));
  osc.start(v.at);
  osc.stop(v.at + v.dur);
}

function hiss(
  c: AudioContext,
  out: AudioNode,
  v: Voice & { from: number; to?: number; filter: BiquadFilterType; q?: number },
): void {
  const src = c.createBufferSource();
  src.buffer = noise;
  const f = c.createBiquadFilter();
  f.type = v.filter;
  f.Q.value = v.q ?? 0.8;
  f.frequency.setValueAtTime(v.from, v.at);
  if (v.to) f.frequency.exponentialRampToValueAtTime(v.to, v.at + v.dur);
  src.connect(f);
  f.connect(envelope(c, out, v));
  src.start(v.at, Math.random() * 0.4, v.dur);
}

/** 1 damage is a tap, 8 and more is as heavy as it gets. */
function weight(amount: number): number {
  return Math.min(1, Math.max(1, amount) / 8);
}

function playCue(c: AudioContext, out: AudioNode, cue: Cue, at: number): void {
  switch (cue.kind) {
    case "flip":
      hiss(c, out, { at, dur: 0.16, gain: 0.35, attack: 0.05, from: 900, to: 3800, filter: "bandpass" });
      hiss(c, out, { at: at + 0.16, dur: 0.05, gain: 0.3, from: 2200, filter: "lowpass" });
      return;
    case "summon":
      tone(c, out, { at, dur: 0.14, gain: 0.45, from: 190, to: 95 });
      hiss(c, out, { at, dur: 0.06, gain: 0.25, from: 1500, filter: "lowpass" });
      return;
    case "hit": {
      const w = weight(cue.amount);
      tone(c, out, { at, dur: 0.13 + 0.14 * w, gain: 0.5 + 0.4 * w, from: 230 - 70 * w, to: 48 });
      hiss(c, out, { at, dur: 0.07 + 0.09 * w, gain: 0.35 + 0.35 * w, from: 3200, to: 500, filter: "lowpass" });
      return;
    }
    case "barrier": {
      const w = weight(cue.amount);
      const dur = 0.2 + 0.2 * w;
      const gain = 0.2 + 0.2 * w;
      tone(c, out, { at, dur, gain, from: 640 - 160 * w, type: "triangle" });
      tone(c, out, { at, dur: dur * 0.7, gain: gain * 0.6, from: (640 - 160 * w) * 2.41 });
      tone(c, out, { at, dur: 0.16, gain: 0.35 + 0.3 * w, from: 130, to: 50 });
      return;
    }
    case "break":
      hiss(c, out, { at, dur: 0.55, gain: 0.7, from: 6500, to: 700, filter: "bandpass", q: 0.5 });
      tone(c, out, { at, dur: 0.5, gain: 0.8, from: 120, to: 32 });
      [2093, 2637, 3136, 1760].forEach((from, i) => {
        tone(c, out, { at: at + 0.04 + i * 0.045, dur: 0.22, gain: 0.12, from, type: "triangle" });
      });
      return;
    case "death":
      tone(c, out, { at: at + 0.05, dur: 0.34, gain: 0.22, from: 330, to: 70, type: "sawtooth" });
      return;
    case "heal":
      tone(c, out, { at, dur: 0.2, gain: 0.16, attack: 0.02, from: 660 });
      tone(c, out, { at: at + 0.08, dur: 0.28, gain: 0.16, attack: 0.02, from: 990 });
      return;
  }
}

/** `delayMs` lines a hit up with the moment the lunge lands. */
export function playStepSounds(events: BoardEvent[], delayMs = 0): void {
  const cues = cuesFor(events);
  if (!cues.length) return;
  const b = freshBus();
  if (!b) return;
  const now = b.c.currentTime + 0.005;
  for (const cue of cues) {
    const moves = cue.kind === "flip" || cue.kind === "summon";
    playCue(b.c, b.out, cue, moves ? now : now + delayMs / 1000);
  }
}

const RESULT_NOTES: Record<ResultSound, number[]> = {
  win: [523.25, 659.25, 783.99, 1046.5],
  lose: [392, 311.13, 261.63],
  draw: [440, 440],
};

export function playResultSound(result: ResultSound): void {
  const b = freshBus();
  if (!b) return;
  const now = b.c.currentTime + 0.02;
  const notes = RESULT_NOTES[result];
  notes.forEach((from, i) => {
    const last = i === notes.length - 1;
    tone(b.c, b.out, {
      at: now + i * 0.13,
      dur: last ? 0.7 : 0.26,
      gain: 0.26,
      attack: 0.012,
      from,
      type: "triangle",
    });
  });
}

/** Lets the person hear the level they just chose. */
export function playSample(): void {
  playStepSounds([{ kind: "health", p: 0, l: 0, s: 0, delta: -4 }]);
}
