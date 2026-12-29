import { alignmentFaceChip, alignmentForId, alignmentTitle } from "./alignment.ts";
import { artImgHtml } from "./art.ts";
import { HEART_ICON, SWORD_ICON } from "./icons.ts";
import { esc, FIELD_EXTRA_ICONS, formatCardText, hasOngoingTrigger, KEYWORD_ICONS, keywordSlug } from "./cardText.ts";
import { laneName, placeName } from "./places.ts";
import type { CardView, Catalog, CatalogCard, GameView, LocView, Plan, Traits, UnitView } from "./types.ts";
import { handCards, handCount, playHandUid, traitBadges } from "./types.ts";
import { describePlay, type DescribePlayOpts, type Highlight as HL } from "./plan.ts";

export { esc };

export function baseStatsForId(
  cat: Catalog | undefined,
  id: string,
): { power: number; health: number } | undefined {
  const c = cat?.cards.find((x) => x.id === id);
  if (!c) return undefined;
  return { power: c.power, health: c.health };
}

export function catalogBasesForUnit(
  cat: Catalog | undefined,
  u: UnitView,
): { power: number; health: number } {
  const fromCatalog = baseStatsForId(cat, u.id);
  if (fromCatalog === undefined) return { power: u.power, health: u.health };
  return fromCatalog;
}

export function unitHealthValue(u: UnitView): number {
  return u.health - u.damage;
}

export function statHealthClass(u: UnitView, baseHealth: number): string {
  if (u.damage > 0) return "hp stat-damaged";
  if (u.health > baseHealth) return "hp stat-buffed";
  return "hp";
}

export function statPowerClass(u: UnitView, basePower: number): string {
  if (u.power > basePower) return "pow stat-buffed";
  if (u.power < basePower) return "pow stat-reduced";
  return "pow";
}

export function statCostClass(c: CardView): string {
  const base = c.printedCost ?? c.cost;
  if (c.cost < base) return "cost-badge stat-buffed";
  if (c.cost > base) return "cost-badge stat-reduced";
  return "cost-badge";
}

export function healthStatDetail(u: UnitView, baseHealth: number): string {
  const cur = unitHealthValue(u);
  if (u.damage > 0) return `Health ${cur} (max ${u.health}, ${u.damage} damage)`;
  if (u.health > baseHealth) return `Health ${cur} (max ${u.health}, base ${baseHealth})`;
  return `Health ${cur}`;
}

export function attackStatDetail(u: UnitView, basePower: number): string {
  const delta = u.power - basePower;
  if (delta > 0) return `Attack ${u.power} (base ${basePower}, +${delta})`;
  if (delta < 0) return `Attack ${u.power} (base ${basePower}, ${delta})`;
  return `Attack ${u.power}`;
}

export function unitTipStats(
  u: UnitView,
  basePower: number,
  baseHealth: number,
  printedCost?: number,
): string {
  const lines: string[] = [];
  if (printedCost !== undefined) lines.push(`Cost ${printedCost}`);
  lines.push(attackStatDetail(u, basePower));
  lines.push(healthStatDetail(u, baseHealth));
  return lines.join("\n");
}

function deltaMarker(cur: number, base: number): string {
  if (cur > base) return `<span class="stat-marker" aria-hidden="true">▲</span>`;
  if (cur < base) return `<span class="stat-marker" aria-hidden="true">▼</span>`;
  return "";
}

function powerMarker(u: UnitView, basePower: number): string {
  return deltaMarker(u.power, basePower);
}

function healthStatLabel(u: UnitView, baseHealth: number): string {
  if (u.damage > 0) return "damaged";
  if (u.health > baseHealth) return "buffed";
  return "health";
}

function powerStatLabel(u: UnitView, basePower: number): string {
  if (u.power > basePower) return "buffed attack";
  if (u.power < basePower) return "reduced attack";
  return "attack";
}

function costStatDetail(c: CardView): string {
  const base = c.printedCost ?? c.cost;
  if (c.cost === base) return `Cost ${c.cost}`;
  const delta = c.cost - base;
  const sign = delta > 0 ? `+${delta}` : String(delta);
  return `Cost ${c.cost} (base ${base}, ${sign})`;
}

export type CellChange =
  | { kind: "space"; p: number; l: number; s: number; movedFrom?: { l: number; s: number } }
  | { kind: "barrier"; p: number; l: number };

/** Diff two god-views: spaces and barriers whose JSON state differs. No rules. */
export function viewDiff(prev: GameView | undefined, cur: GameView): CellChange[] {
  if (!prev) return [];
  const out: CellChange[] = [];
  const prevPos = new Map<number, { p: number; l: number; s: number }>();
  for (let p = 0; p < 2; p++) {
    for (let l = 0; l < 3; l++) {
      for (let s = 0; s < 3; s++) {
        const u = prev.board[p]![l]![s];
        if (u) prevPos.set(u.uid, { p, l, s });
      }
    }
  }
  for (let p = 0; p < 2; p++) {
    for (let l = 0; l < 3; l++) {
      const pb = prev.players[p]!.barriers[l]!;
      const cb = cur.players[p]!.barriers[l]!;
      if (pb.hp !== cb.hp || pb.max !== cb.max || pb.respawned !== cb.respawned) {
        out.push({ kind: "barrier", p, l });
      }
      for (let s = 0; s < 3; s++) {
        const pu = prev.board[p]![l]![s];
        const cu = cur.board[p]![l]![s];
        const prevFd = Boolean(prev.faceDown?.[p]?.[l]?.[s]);
        const curFd = Boolean(cur.faceDown?.[p]?.[l]?.[s]);
        if (JSON.stringify(pu) !== JSON.stringify(cu) || prevFd !== curFd) {
          let movedFrom: { l: number; s: number } | undefined;
          if (cu) {
            const from = prevPos.get(cu.uid);
            if (from && (from.p !== p || from.l !== l || from.s !== s)) {
              movedFrom = { l: from.l, s: from.s };
            }
          }
          out.push({ kind: "space", p, l, s, movedFrom });
        }
      }
    }
  }
  return out;
}

function movedFromOf(
  changed: CellChange[],
  p: number,
  l: number,
  s: number,
): { l: number; s: number } | undefined {
  const c = changed.find((x) => x.kind === "space" && x.p === p && x.l === l && x.s === s);
  return c && c.kind === "space" ? c.movedFrom : undefined;
}

function isChanged(changed: CellChange[], kind: CellChange["kind"], p: number, l: number, s?: number): boolean {
  return changed.some((c) => {
    if (c.kind !== kind || c.p !== p || c.l !== l) return false;
    if (c.kind === "space") return c.s === s;
    return true;
  });
}

function isHl(hls: HL[], kind: HL["kind"], p: number, l: number, s?: number): HL | undefined {
  return hls.find((h) => {
    if (h.kind !== kind || h.p !== p || h.l !== l) return false;
    if (h.kind === "space") return h.s === s;
    return true;
  });
}

function ownerLetter(owner: number): "A" | "B" {
  return owner === 0 ? "A" : "B";
}

function locUsedMarkup(loc: LocView): { cls: string; title: string; tags: string } {
  if (!loc.revealed) return { cls: "", title: "", tags: "" };
  if (loc.usedUp) {
    const ruined = Boolean(loc.ruined);
    const label = ruined ? "Ruined" : "Used";
    return {
      cls: "used-up",
      title: ruined ? "Ruined" : "One-time effect already happened",
      tags: `<span class="loc-used-tag">${esc(label)}</span>`,
    };
  }
  const usedBy = loc.usedBy ?? [false, false];
  const tags: string[] = [];
  if (usedBy[0]) {
    tags.push(`<span class="loc-used-tag owner-a">Used by ${ownerLetter(0)}</span>`);
  }
  if (usedBy[1]) {
    tags.push(`<span class="loc-used-tag owner-b">Used by ${ownerLetter(1)}</span>`);
  }
  return { cls: "", title: "", tags: tags.join("") };
}

type FieldIcon = { label: string; slug: string; icon: string };

const ATK_SLOT: { label: (t: Traits) => string | null }[] = [
  { label: (t) => (t.firstStrike ? "First Strike" : null) },
  { label: (t) => (t.doubleAttack ? "Double Attack" : null) },
  { label: (t) => (t.snipe ? `Snipe ${t.snipe}` : null) },
  { label: (t) => (t.trample ? "Trample" : null) },
];

const OTHER_SLOT: { label: (t: Traits) => string | null }[] = [
  { label: (t) => (t.movable ? "Move" : null) },
  { label: (t) => (t.defender ? "Defender" : null) },
  { label: (t) => (t.rebirth ? "Rebirth" : null) },
];

function fieldIcon(label: string, icon: string): FieldIcon {
  return { label, slug: keywordSlug(label), icon };
}

function collectSlot(t: Traits, specs: { label: (t: Traits) => string | null }[]): FieldIcon[] {
  const out: FieldIcon[] = [];
  for (const spec of specs) {
    const label = spec.label(t);
    if (!label) continue;
    const icon = KEYWORD_ICONS[keywordSlug(label)];
    if (!icon) continue;
    out.push(fieldIcon(label, icon));
  }
  return out;
}

function kwIconHtml(it: FieldIcon, i: number): string {
  return `<span class="kw-icon kw-${it.slug}" style="--kw-i:${i}" title="${esc(it.label)}" aria-label="${esc(it.label)}">${it.icon}</span>`;
}

function slotHtml(slot: string, items: FieldIcon[]): string {
  if (!items.length) return "";
  const shown = items.slice(0, 3);
  const extra = items.length - shown.length;
  const icons = shown.map((it, i) => kwIconHtml(it, i)).join("");
  const pip =
    extra > 0
      ? `<span class="kw-more" title="+${extra} more" aria-label="+${extra} more">+${extra}</span>`
      : "";
  return `<span class="kw-slot kw-slot-${slot}" style="--kw-n:${shown.length}">${icons}${pip}</span>`;
}

function stunSparklesHtml(): string {
  const sparks = Array.from(
    { length: 8 },
    (_, i) => `<span class="kw-sparkle" style="--i:${i}"></span>`,
  ).join("");
  return `<span class="kw-stun" aria-hidden="true">${sparks}</span>`;
}

function fieldAriaKeywords(u: UnitView): string[] {
  const out = traitBadges(u.traits).filter((b) => b !== "Temporary");
  if (!u.silenced) {
    if (hasOngoingTrigger(u.text)) out.push("Ongoing");
    if (u.text.includes("On Death:")) out.push("On Death");
  }
  return out;
}

function fieldKeywordMarkup(u: UnitView): { classes: string; html: string } {
  const t = u.traits ?? {};
  const atk = collectSlot(t, ATK_SLOT);
  const other = collectSlot(t, OTHER_SLOT).filter((it) => !(u.moveUsed && it.slug === "move"));
  const bottom: FieldIcon[] = [];
  if (t.deathtouch && KEYWORD_ICONS.deathtouch) {
    bottom.push(fieldIcon("Deathtouch", KEYWORD_ICONS.deathtouch));
  }
  if (!u.silenced) {
    if (hasOngoingTrigger(u.text) && FIELD_EXTRA_ICONS.ongoing) {
      bottom.push({ label: "Ongoing", slug: "ongoing", icon: FIELD_EXTRA_ICONS.ongoing });
    }
    if (u.text.includes("On Death:") && FIELD_EXTRA_ICONS["on-death"]) {
      bottom.push({ label: "On Death", slug: "on-death", icon: FIELD_EXTRA_ICONS["on-death"] });
    }
  }
  const classes = [t.shield ? "shielded" : "", t.stun ? "stunned" : ""].filter(Boolean).join(" ");
  const html = [
    slotHtml("tl", atk),
    slotHtml("tr", other),
    slotHtml("bc", bottom),
    t.stun ? stunSparklesHtml() : "",
  ].join("");
  return { classes, html };
}

function unitHtml(
  u: UnitView,
  bottom: number,
  extraClass: string,
  extraAttr: string,
  cat: Catalog | undefined,
): string {
  const you = u.owner === bottom;
  const ownerClass = u.owner === 0 ? "owner-a" : "owner-b";
  const who = you ? "Yours" : "Opponent";
  const side = ownerLetter(u.owner);
  const field = fieldKeywordMarkup(u);
  const kwAria = fieldAriaKeywords(u);
  const kwBit = kwAria.length ? `, ${esc(kwAria.join(", "))}` : "";
  const { power: catalogPower, health: catalogHealth } = catalogBasesForUnit(cat, u);
  const hpVal = unitHealthValue(u);
  const powClass = statPowerClass(u, catalogPower);
  const hpClass = statHealthClass(u, catalogHealth);
  const powLabel = powerStatLabel(u, catalogPower);
  const hpLabel = healthStatLabel(u, catalogHealth);
  const printedCost = cat?.cards.find((c) => c.id === u.id)?.cost;
  const tipStats = unitTipStats(u, catalogPower, catalogHealth, printedCost);
  const align = alignmentForId(u.id);
  const art = artImgHtml(u.id);
  const hasArt = art ? "has-art" : "";
  const notes = kwAria.length ? `Now: ${kwAria.join(", ")}` : "";
  const silencedAttr = u.silenced ? ` data-silenced="true"` : "";
  return `<button type="button" class="space unit ${ownerClass} ${hasArt} ${field.classes} ${extraClass}" ${extraAttr}
      data-card-name="${esc(u.name)}" data-unit-name="${esc(u.name)}" data-uid="${u.uid}" data-card-id="${esc(u.id)}"
      data-kind="unit" data-alignment="${esc(align)}"${silencedAttr}
      data-text="${esc(u.text)}" data-tip-stats="${esc(tipStats)}" data-tip-notes="${esc(notes)}"
      aria-label="${who} (${side}) ${esc(u.name)}, ${esc(alignmentTitle(align))}, ${powLabel} ${u.power}, ${hpLabel} ${hpVal}${kwBit}">
      ${art}
      <span class="align-face">${alignmentFaceChip(align)}</span>
      <span class="owner-tag" aria-hidden="true">${side}</span>
      <span class="who">${who} · ${side}</span>
      <span class="card-name">${esc(u.name)}</span>
      <span class="stats"><span class="${powClass}" title="${esc(powLabel)}">${SWORD_ICON}${u.power}${powerMarker(u, catalogPower)}</span> <span class="${hpClass}" title="${esc(hpLabel)}">${HEART_ICON}${hpVal}</span></span>
      ${field.html}
    </button>`;
}

function barrierHtml(
  view: GameView,
  p: 0 | 1,
  l: number,
  bottom: number,
  highlights: HL[],
  changed: CellChange[],
): string {
  const b = view.players[p].barriers[l]!;
  const hl = isHl(highlights, "barrier", p, l);
  const ch = isChanged(changed, "barrier", p, l);
  const who = p === bottom ? "Your" : "Opponent";
  const side = ownerLetter(p);
  const resp = b.respawned ? "respawned" : "original";
  const shieldMark = b.shield
    ? ` <span class="barrier-shield" title="Shield: absorbs the next damage">${KEYWORD_ICONS.shield}</span>`
    : "";
  const shieldAria = b.shield ? ", Shield" : "";
  const pct = b.max > 0 ? Math.max(0, Math.min(100, (100 * b.hp) / b.max)) : 0;
  const hpLabel = `<b class="hp-now">${b.hp}</b><span class="hp-max">/${b.max}</span>`;
  const barrierNotes = [
    b.shield ? "Shield: absorbs the next damage." : "",
    b.respawned ? "Destroyed once already and came back." : "",
  ].filter(Boolean);
  const barrierTip = barrierNotes.length
    ? ` data-card-name="${who} barrier" data-text="${esc(barrierNotes.join("\n"))}"`
    : "";
  const hpBand = pct <= 25 ? "hp-low" : pct <= 50 ? "hp-mid" : "";
  return `<button type="button" class="barrier ${hl ? "highlight" : ""} ${ch ? "changed" : ""} ${b.respawned ? "respawned" : ""} ${b.shield ? "shielded" : ""} ${p === 0 ? "owner-a" : "owner-b"}"
        data-act="barrier" data-p="${p}" data-l="${l}"${barrierTip}
        aria-label="${who} (${side}) barrier at ${laneName(l)}: ${b.hp} of ${b.max} HP, ${resp}${shieldAria}${hl ? ". Legal barrier target" : ""}">
        <span class="owner-tag" aria-hidden="true">${side}</span>
        <span class="hp-readout">${hpLabel}${b.respawned ? " <span class=\"respawn-mark\" title=\"respawned\">↺</span>" : ""}${shieldMark}</span>
        <span class="hp-track" aria-hidden="true"><span class="hp-fill ${hpBand}" style="width:${pct}%"></span></span>
      </button>`;
}

export function renderBoard(
  el: HTMLElement,
  view: GameView,
  opts: {
    bottom: 0 | 1;
    highlights: HL[];
    ghosts: { l: number; s: number; name: string; id?: string }[];
    changed?: CellChange[];
    catalog?: Catalog;
  },
): void {
  const cat = opts.catalog;
  const cardNames = cat?.cards.map((c) => c.name) ?? [];
  const top = (1 - opts.bottom) as 0 | 1;
  const changed = opts.changed ?? [];
  const lanes: string[] = [];
  for (let l = 0; l < 3; l++) {
    const loc = view.locations[l]!;
    const used = locUsedMarkup(loc);
    const locBody = loc.revealed
      ? `<span class="loc-heading"><span class="loc-tag" aria-hidden="true">${laneName(l)}</span><span class="card-name">${esc(loc.name ?? "Location")}</span>${used.tags}</span><span class="loc-text">${formatCardText(loc.text ?? "", { selfName: loc.name, cardNames })}</span>`
      : `<span class="loc-heading"><span class="loc-tag" aria-hidden="true">${laneName(l)}</span><span class="card-name">Reveals in round ${l + 1}</span></span>`;
    const spaces = (p: 0 | 1): string => {
      const bits: string[] = [];
      for (let s = 0; s < 3; s++) {
        const u = view.board[p][l]![s];
        const hl = isHl(opts.highlights, "space", p, l, s);
        const ch = isChanged(changed, "space", p, l, s);
        const moved = movedFromOf(changed, p, l, s);
        const movedNote = moved ? `moved from ${placeName(moved.l, moved.s)}` : "";
        const ghost = p === opts.bottom ? opts.ghosts.find((g) => g.l === l && g.s === s) : undefined;
        const cls = [hl ? "highlight" : "", ch ? "changed" : "", ghost && !u ? "ghost" : ""].join(" ");
        const reason = hl?.reason ?? (ghost ? "Planned unit" : "Empty space");
        const label = `${p === opts.bottom ? "Your" : "Opponent"} ${placeName(l, s)}`;
        const movedAttr = movedNote
          ? ` data-moved-from="L${moved!.l} S${moved!.s}" title="${esc(movedNote)}"`
          : "";
        if (u) {
          bits.push(
            unitHtml(
              u,
              opts.bottom,
              cls,
              `data-act="space" data-p="${p}" data-l="${l}" data-s="${s}" data-uid="${u.uid}"${movedAttr}`,
              cat,
            ),
          );
        } else if (view.faceDown?.[p]?.[l]?.[s]) {
          const side = ownerLetter(p);
          const who = p === opts.bottom ? "Your" : "Opponent";
          bits.push(
            `<button type="button" class="space card back ${p === 0 ? "owner-a" : "owner-b"} ${cls}" data-act="space" data-p="${p}" data-l="${l}" data-s="${s}"${movedAttr}
              aria-label="${who} (${side}) ${placeName(l, s)}. Face-down${movedNote ? `. ${movedNote}` : ""}">
              <span class="owner-tag" aria-hidden="true">${side}</span>
            </button>`,
          );
        } else if (ghost) {
          const art = artImgHtml(ghost.id ?? "");
          const hasArt = art ? "has-art" : "";
          bits.push(
            `<button type="button" class="space ghost ${hasArt} ${cls}" data-act="space" data-p="${p}" data-l="${l}" data-s="${s}"
              data-card-id="${esc(ghost.id ?? "")}"
              aria-label="${label}: planned ${esc(ghost.name)}. ${reason}">
              ${art}
              <span class="who">Planned</span><span class="card-name">${esc(ghost.name)}</span>
            </button>`,
          );
        } else {
          bits.push(
            `<button type="button" class="space empty ${cls}" data-act="space" data-p="${p}" data-l="${l}" data-s="${s}"
              aria-label="${label}. ${reason}"></button>`,
          );
        }
      }
      return `<div class="spaces">${bits.join("")}</div>`;
    };
    const locCls = ["loc-card", loc.revealed ? "" : "hidden", used.cls].filter(Boolean).join(" ");
    const locTip = loc.revealed && loc.text ? ` data-text="${esc(loc.text)}" data-card-name="${esc(loc.name ?? "Location")}" data-tip-notes="${esc(used.title)}"` : "";
    const locTitle = used.title ? ` title="${esc(used.title)}"` : "";
    const laneTarget = opts.highlights.some((h) => h.l === l) ? " lane-target" : "";
    lanes.push(`<div class="lane${laneTarget}">
      ${barrierHtml(view, top, l, opts.bottom, opts.highlights, changed)}
      ${spaces(top)}
      <div class="${locCls}"${locTitle}${locTip}>${locBody}</div>
      ${spaces(opts.bottom)}
      ${barrierHtml(view, opts.bottom, l, opts.bottom, opts.highlights, changed)}
    </div>`);
  }
  el.innerHTML = lanes.join("");
}

export function isTempHandCard(c: CardView): boolean {
  return Boolean(c.temporary) || c.discardBeforeCombat != null;
}

export function tempHandTooltipLine(c: CardView, round: number): string | null {
  if (!isTempHandCard(c)) return null;
  const d = c.discardBeforeCombat;
  if (d != null && d > round) return "Discarded before combat next round if not played.";
  return "Discarded before combat if not played.";
}

function cardStatUnit(c: CardView): UnitView {
  return {
    uid: c.uid ?? 0,
    id: c.id,
    name: c.name,
    power: c.power,
    health: c.health,
    damage: 0,
    remaining: c.health,
    traits: c.traits,
    owner: 0,
    movedThisRound: false,
    text: c.text,
  };
}

function cardFace(
  c: CardView,
  extra: string,
  owner: 0 | 1 | null,
  selected: boolean,
  round: number,
  cantPlay = false,
): string {
  const badges = traitBadges(c.traits)
    .map((b) => `<span class="badge">${esc(b)}</span>`)
    .join("");
  const ownerClass = owner === 0 ? "owner-a" : owner === 1 ? "owner-b" : "";
  const basePower = c.basePower ?? c.power;
  const baseHealth = c.baseHealth ?? c.health;
  const asUnit = c.kind === "unit" ? cardStatUnit(c) : null;
  const powClass = asUnit ? statPowerClass(asUnit, basePower) : "";
  const hpClass =
    asUnit == null
      ? ""
      : c.health > baseHealth
        ? "hp stat-buffed"
        : c.health < baseHealth
          ? "hp stat-reduced"
          : "hp";
  const powLabel = asUnit ? powerStatLabel(asUnit, basePower) : "";
  const hpLabel =
    asUnit == null
      ? ""
      : c.health > baseHealth
        ? "buffed"
        : c.health < baseHealth
          ? "reduced health"
          : "health";
  const stats =
    asUnit != null
      ? `<span class="${powClass}" title="${esc(powLabel)}">${SWORD_ICON}${c.power}${powerMarker(asUnit, basePower)}</span> <span class="${hpClass}" title="${esc(hpLabel)}">${HEART_ICON}${c.health}${deltaMarker(c.health, baseHealth)}</span>`
      : `<span class="spell-kind">Spell</span>`;
  const base = c.printedCost ?? c.cost;
  const costClass = statCostClass(c);
  const costLabel =
    c.cost < base ? "discounted cost" : c.cost > base ? "increased cost" : "cost";
  const tipStats =
    asUnit != null
      ? [costStatDetail(c), attackStatDetail(asUnit, basePower), healthStatDetail(asUnit, baseHealth)].join("\n")
      : costStatDetail(c);
  const align = alignmentForId(c.id, c.alignment);
  const art = artImgHtml(c.id);
  const hasArt = art ? "has-art" : "";
  const temp = isTempHandCard(c);
  const tempLine = tempHandTooltipLine(c, round);
  const tempAttr = tempLine ? ` data-tip-temp="${esc(tempLine)}"` : "";
  return `<button type="button" class="card ${ownerClass} ${hasArt} ${temp ? "temp" : ""} ${cantPlay ? "cant-play" : ""} ${selected ? "highlight" : ""}" ${extra}
      data-card-name="${esc(c.name)}" data-card-id="${esc(c.id)}" data-kind="${esc(c.kind)}" data-alignment="${esc(align)}"
      data-text="${esc(c.text)}" data-tip-stats="${esc(tipStats)}"${tempAttr}
      aria-label="${esc(c.name)}, ${esc(alignmentTitle(align))}, ${costLabel} ${c.cost}, ${asUnit != null ? `${powLabel} ${c.power}, ${hpLabel} ${c.health}` : "spell"}">
      ${art}
      <span class="${costClass}" title="${esc(costLabel)}">${c.cost}</span>
      ${temp ? `<span class="temp-badge" aria-hidden="true">TEMP</span>` : ""}
      <span class="align-face">${alignmentFaceChip(align)}</span>
      <span class="card-name">${esc(c.name)}</span>
      <span class="stats">${stats}</span>
      <span class="badges">${badges}</span>
    </button>`;
}

export function renderHand(
  el: HTMLElement,
  view: GameView,
  player: 0 | 1,
  opts: { hidden: boolean; selectedUid: number | null; used: number[]; playable?: Set<number | null>; ownerLabel: string },
): void {
  const pl = view.players[player];
  if (opts.hidden) {
    const n = handCount(pl.hand);
    // Newest on the left: reverse display only. Storage index 0 stays oldest.
    const backs = Array.from({ length: n }, (_, i) => {
      return `<button type="button" class="card back" aria-label="${opts.ownerLabel} face-down card ${i + 1} of ${n}"></button>`;
    }).join("");
    el.innerHTML = `<div class="hand-inner" style="--n:${n}">${backs || `<span class="who">${opts.ownerLabel}: empty hand</span>`}</div>`;
    return;
  }
  const cards = handCards(pl.hand);
  const display = cards.slice().reverse();
  el.innerHTML = `<div class="hand-inner" style="--n:${display.length}">${display
    .map((c) => {
      const used = opts.used.includes(c.uid ?? -1);
      const extra = `data-act="hand" data-uid="${c.uid ?? ""}" data-owner="${player}" ${used ? "disabled" : ""}`;
      const cant = !used && opts.playable != null && !opts.playable.has(c.uid ?? null);
      return cardFace(c, extra, player, (c.uid ?? null) === opts.selectedUid, view.round, cant);
    })
    .join("")}</div>`;
}

function legendaryTipText(c: CatalogCard): string {
  const bits: string[] = [];
  const start = c.gameStart || c.legendaryPower;
  if (start) bits.push(start);
  if (c.text) bits.push(c.text);
  return bits.join("\n") || c.name;
}

export function renderLegendary(
  el: HTMLElement,
  view: GameView,
  player: 0 | 1,
  cat: Catalog | undefined,
  opts: { ownerLabel: string },
): void {
  const id = view.players[player]?.legendary;
  const c = id ? cat?.cards.find((x) => x.id === id) : undefined;
  const name = c?.name ?? id ?? "Legendary";
  const cost = c?.cost ?? "";
  const align = c ? alignmentForId(c.id, c.alignment) : "";
  const art = id ? artImgHtml(id) : "";
  const hasArt = art ? "has-art" : "";
  const ownerClass = player === 0 ? "owner-a" : "owner-b";
  const side = ownerLetter(player);
  const text = c ? legendaryTipText(c) : "";
  const kind = c?.kind ?? "unit";
  el.innerHTML = `<button type="button" class="card legendary ${ownerClass} ${hasArt}" data-legendary="1"
      data-card-name="${esc(name)}" data-card-id="${esc(id ?? "")}" data-kind="${esc(kind)}" data-alignment="${esc(align)}"
      data-text="${esc(text)}"
      aria-label="${opts.ownerLabel} Legendary: ${esc(name)}${cost !== "" ? `, cost ${cost}` : ""}">
      ${art}
      ${cost !== "" ? `<span class="cost-badge">${cost}</span>` : ""}
      <span class="align-face">${align ? alignmentFaceChip(align) : ""}</span>
      <span class="who">Legendary · ${side}</span>
      <span class="card-name">${esc(name)}</span>
    </button>`;
}

export function renderPlanList(
  el: HTMLElement,
  plan: Plan,
  nameOf: (uid: number) => string,
  opts?: Omit<DescribePlayOpts, "prior">,
): void {
  if (!plan.length) {
    el.innerHTML = `<span class="plan-empty">Plan is empty. You can still reveal.</span>`;
    return;
  }
  el.innerHTML = plan
    .map((p, i) => {
      const hand = playHandUid(p);
      const handAttr = hand != null ? ` data-hand-uid="${hand}"` : "";
      const text = describePlay(p, nameOf, { ...opts, prior: plan.slice(0, i) });
      return `<div class="plan-item"${handAttr}>
          <span>${i + 1}. ${esc(text)}</span>
          <button type="button" data-act="undo-item" data-i="${i}" aria-label="Undo ${esc(text)}">Undo</button>
        </div>`;
    })
    .join("");
}

export function headerView(
  view: GameView | null,
  mode: string,
  version: string,
  acting: number | null,
  planManaLeft: number | null = null,
): void {
  const round = document.getElementById("roundNumber")!;
  const pri = document.getElementById("priorityPlayer")!;
  const mana = document.getElementById("manaLeft")!;
  const phase = document.getElementById("phaseLabel")!;
  const modeEl = document.getElementById("modeLabel")!;
  const ver = document.getElementById("engineVersion")!;
  ver.textContent = version;
  modeEl.textContent = mode;
  const orderEl = document.getElementById("revealOrderHeader");
  if (!view) {
    delete document.body.dataset.ingame;
    round.textContent = "—";
    pri.textContent = "—";
    mana.textContent = "—";
    phase.textContent = "—";
    if (orderEl) orderEl.textContent = "—";
    const planMana = document.getElementById("planMana");
    if (planMana) planMana.textContent = "—";
    return;
  }
  round.textContent = String(view.round);
  document.body.dataset.ingame = "1";
  pri.textContent = view.priority === 0 ? "A" : "B";
  if (orderEl) {
    const who = view.priority === 0 ? "A" : "B";
    const n = view.round === 0 ? 1 : view.round;
    orderEl.textContent = `Round ${n}: ${who} reveals first`;
  }
  const who = acting != null ? view.players[acting] : view.players[0];
  let manaText = "—";
  if (view.phase === "Plan") {
    manaText =
      planManaLeft != null ? `${planManaLeft}/${who.maxMana}` : `${who.mana}/${who.maxMana}`;
  }
  mana.textContent = manaText;
  const planMana = document.getElementById("planMana");
  if (planMana) planMana.textContent = manaText;
  phase.textContent = view.phase;
}

/** Shown as pips on the player plates; the engine decides the actual result. */
const BARRIERS_TO_LOSE = 2;

let sideNames: [string, string] = ["Player A", "Player B"];

/** Names on the player plates, e.g. "You" and "Bot". */
export function setSideNames(names: [string, string]): void {
  sideNames = names;
}

export type SideManaOpts = {
  acting: number | null;
  humanPlanning: boolean;
  planManaLeft: number | null;
};

function playerManaNumerator(
  p: 0 | 1,
  view: GameView,
  opts: SideManaOpts,
): number {
  const pl = view.players[p]!;
  if (
    view.phase === "Plan" &&
    opts.humanPlanning &&
    opts.acting === p &&
    opts.planManaLeft != null
  ) {
    return opts.planManaLeft;
  }
  return pl.mana;
}

function fillSideManaBadge(
  el: HTMLElement,
  p: 0 | 1,
  view: GameView,
  opts: SideManaOpts,
  deckCountId: string,
): void {
  const pl = view.players[p]!;
  const num = playerManaNumerator(p, view, opts);
  const letter = ownerLetter(p);
  const ownerClass = `owner-${letter.toLowerCase()}`;
  const deckN = pl.deckCount;
  el.hidden = false;
  el.className = `player-mana-badge ${ownerClass}`;
  el.replaceChildren();
  const letterEl = document.createElement("span");
  letterEl.className = "side-letter";
  letterEl.setAttribute("aria-hidden", "true");
  letterEl.textContent = letter;
  const fig = document.createElement("span");
  fig.className = "mana-fig";
  fig.textContent = `${num}/${pl.maxMana}`;
  const deckEl = document.createElement("span");
  deckEl.id = deckCountId;
  deckEl.className = `deck-count ${ownerClass}${deckN === 0 ? " deck-count-empty" : ""}`;
  deckEl.title = "Cards left in deck";
  deckEl.setAttribute("aria-label", `Player ${letter}: ${deckN} cards left in deck`);
  const deckGlyph = document.createElement("span");
  deckGlyph.className = "deck-glyph";
  deckGlyph.setAttribute("aria-hidden", "true");
  const deckNum = document.createElement("span");
  deckNum.className = "deck-num";
  deckNum.textContent = String(deckN);
  deckEl.append(deckGlyph, deckNum);
  const nameEl = document.createElement("span");
  nameEl.className = "side-name";
  nameEl.textContent = sideNames[p];
  const lives = document.createElement("span");
  lives.className = "lives";
  const lost = Math.min(BARRIERS_TO_LOSE, pl.destroyed);
  lives.title = `${lost} of ${BARRIERS_TO_LOSE} barriers lost. Losing ${BARRIERS_TO_LOSE} loses the game.`;
  lives.setAttribute("aria-label", lives.title);
  lives.dataset.text = lives.title;
  for (let i = 0; i < BARRIERS_TO_LOSE; i++) {
    const pip = document.createElement("i");
    if (i < lost) pip.className = "lost";
    lives.append(pip);
  }
  el.append(letterEl, nameEl, lives, fig, deckEl);
  el.setAttribute("aria-label", `Player ${letter} mana ${num} of ${pl.maxMana}`);
}

export function paintSideMana(view: GameView | null, bottom: 0 | 1, opts: SideManaOpts): void {
  const topEl = document.getElementById("topPlayerMana");
  const bottomEl = document.getElementById("bottomPlayerMana");
  if (!topEl || !bottomEl) return;
  if (!view) {
    topEl.hidden = true;
    bottomEl.hidden = true;
    topEl.replaceChildren();
    bottomEl.replaceChildren();
    return;
  }
  const topP = (bottom === 0 ? 1 : 0) as 0 | 1;
  fillSideManaBadge(bottomEl, bottom, view, opts, "bottomDeckCount");
  fillSideManaBadge(topEl, topP, view, opts, "topDeckCount");
}
