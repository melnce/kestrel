import { expect, test, type Page } from "@playwright/test";
import { formatCardText } from "../src/cardText.ts";
import { boot } from "./helpers.ts";
import { loadSnapshot } from "./stat-seeds.ts";

const ARTIFACTS = "/opt/cursor/artifacts";

function textsForClass(html: string, cls: string): string[] {
  const out: string[] = [];
  const re = new RegExp(`<span class="[^"]*\\b${cls}\\b[^"]*">([\\s\\S]*?)</span>`, "g");
  let m: RegExpExecArray | null;
  while ((m = re.exec(html))) {
    out.push(m[1].replace(/<[^>]+>/g, "").replace(/\s+/g, " ").trim());
  }
  return out;
}

test.describe("formatCardText", () => {
  test("Deal 3 damage to ANY character", () => {
    const html = formatCardText("Deal 3 damage to ANY character.", { cardNames: [] });
    expect(textsForClass(html, "ct-dmg")).toEqual(["3 damage"]);
    expect(textsForClass(html, "ct-any")).toEqual(["ANY"]);
  });

  test("Heal 6 damage: heal green, damage not red", () => {
    const html = formatCardText("Heal 6 damage from ANY character or barrier.", { cardNames: [] });
    expect(textsForClass(html, "ct-heal")).toEqual(["Heal 6"]);
    expect(textsForClass(html, "ct-any")).toEqual(["ANY"]);
    expect(html).not.toContain("ct-dmg");
    expect(html).toMatch(/ct-heal[^>]*>Heal 6<\/span> damage/);
  });

  test("Summon Merry Man with stat icons and no emoji", () => {
    const html = formatCardText("Summon a Merry Man [1⚔️/1❤️] on two random spaces.", {
      cardNames: ["Merry Man"],
    });
    expect(textsForClass(html, "ct-name")).toEqual(["Merry Man"]);
    expect(html).toContain("ct-icon-atk");
    expect(html).toContain("ct-icon-hp");
    expect(html).not.toMatch(/[\u2694\u2764]/);
  });

  test("On Reveal +1 mana", () => {
    const html = formatCardText("On Reveal: You get +1 mana next round.", { cardNames: [] });
    expect(textsForClass(html, "ct-trigger")).toEqual(["On Reveal:"]);
    expect(textsForClass(html, "ct-mana")).toEqual(["+1 mana"]);
  });

  test("cost 1 less", () => {
    const html = formatCardText("Your spells cost 1 less to play.", { cardNames: [] });
    expect(textsForClass(html, "ct-mana")).toEqual(["cost 1 less"]);
  });

  test("Double Attack newline On Reveal mid-sentence", () => {
    const html = formatCardText("Double Attack\nWhen an ally On Reveal ability happens, repeat it.", {
      cardNames: [],
    });
    expect(html).toContain("ct-kw-double-attack");
    expect(textsForClass(html, "ct-trigger")).toEqual(["On Reveal"]);
    expect(html).toContain("<br>");
  });

  test("Stun ANY character is a keyword", () => {
    const html = formatCardText("Stun ANY character.", { cardNames: [] });
    expect(html).toContain("ct-kw-stun");
    expect(textsForClass(html, "ct-any")).toEqual(["ANY"]);
  });

  test("Move as a leading verb is not a keyword", () => {
    const html = formatCardText("Move an ally. It deals damage equal to its ⚔️ to the character across from it.", {
      cardNames: [],
    });
    expect(html).not.toContain("ct-kw-move");
    expect(html).toContain("ct-icon-atk");
  });

  test("First Strike, Move are both keywords", () => {
    const html = formatCardText("First Strike, Move", { cardNames: [] });
    expect(html).toContain("ct-kw-first-strike");
    expect(html).toContain("ct-kw-move");
  });

  test("Shield Maiden name is not double-wrapped with Shield keyword", () => {
    const html = formatCardText("Shield Maiden", { cardNames: ["Shield Maiden"] });
    expect(textsForClass(html, "ct-name")).toEqual(["Shield Maiden"]);
    expect(html).not.toContain("ct-kw");
    expect(html.match(/<span /g)?.length).toBe(1);
  });

  test("escapes script tags and ampersands", () => {
    const html = formatCardText('<script>alert(1)</script> & "quotes"', { cardNames: [] });
    expect(html).not.toContain("<script>");
    expect(html).toContain("&lt;script&gt;");
    expect(html).toContain("&amp;");
    expect(html).toContain("&quot;");
  });
});

async function buildHandSnapshot(page: Page, ids: string[]): Promise<string> {
  return page.evaluate((cardIds) => {
    const k = window.__kestrel!;
    const cat = k.catalog;
    const Game = k.Game;
    const deckJson = (d: (typeof cat.decks)[0]) =>
      JSON.stringify({ name: d.name, legendary: d.legendary, cards: d.cards });
    const da = deckJson(cat.decks[0]!);
    const db = deckJson(cat.decks[1] ?? cat.decks[0]!);
    const g = new Game("4", da, db);
    for (let p = 0; p < 2; p++) {
      try {
        g.mulligan(p, g.botMulligan("eager", p, 4 + p));
      } catch {
        g.mulligan(p, 0);
      }
    }
    const snap = JSON.parse(g.snapshot()) as {
      cards: string[];
      state: {
        round: number;
        phase: string;
        next_uid: number;
        players: {
          hand: {
            uid: number;
            card: number;
            cost_delta: number;
            temporary: boolean;
            discard_before_combat: number | null;
          }[];
        }[];
      };
    };
    g.free();
    const idx = (id: string) => {
      const i = snap.cards.indexOf(id);
      if (i < 0) throw new Error(`card id ${id}`);
      return i;
    };
    snap.state.round = 1;
    snap.state.phase = "Plan";
    let uid = snap.state.next_uid;
    snap.state.players[0]!.hand = cardIds.map((id) => ({
      uid: uid++,
      card: idx(id),
      cost_delta: 0,
      temporary: false,
      discard_before_combat: null,
    }));
    snap.state.next_uid = uid;
    return JSON.stringify(snap);
  }, ids);
}

test.describe("card tooltip formatting", () => {
  test.use({ viewport: { width: 1366, height: 768 }, deviceScaleFactor: 2 });

  test("hand and Legendary tooltips use .ct- spans and drop sword emoji", async ({ page }) => {
    await boot(page);
    await page.locator("#modeSelect").selectOption("hotseat");
    await page.locator("#deckASelect").selectOption("three-pigs.json");
    await page.locator("#deckBSelect").selectOption("three-pigs.json");
    const snapshot = await buildHandSnapshot(page, ["rumple", "axe-throw", "ellen-trechend", "reinforcements"]);
    await loadSnapshot(page, snapshot);

    const rumple = page.locator("#bottomHand button.card[data-card-id='rumple']");
    await rumple.hover();
    const tip = page.locator("#cardTip");
    await expect(tip).toBeVisible();
    await expect(tip.locator(".ct-trigger")).toBeVisible();
    await expect(tip.locator(".ct-mana")).toBeVisible();
    expect(await tip.innerHTML()).not.toMatch(/[\u2694\u2764]/);

    const legendary = page.locator("[data-legendary='1']").first();
    await legendary.hover();
    await expect(tip).toBeVisible();
    expect(await tip.locator(".ct-trigger, .ct-kw, .ct-name, .ct-mana").count()).toBeGreaterThan(0);
    expect(await tip.innerHTML()).not.toMatch(/[\u2694\u2764]/);
  });

  test("screenshots of keyword+trigger, damage spell, and summon tooltips", async ({ page }) => {
    await boot(page);
    await page.locator("#modeSelect").selectOption("hotseat");
    await page.locator("#deckASelect").selectOption("three-pigs.json");
    await page.locator("#deckBSelect").selectOption("three-pigs.json");
    const snapshot = await buildHandSnapshot(page, ["ellen-trechend", "axe-throw", "reinforcements"]);
    await loadSnapshot(page, snapshot);

    const shots: { id: string; file: string; cls: string }[] = [
      { id: "ellen-trechend", file: "tooltip_keyword_trigger_ellen_trechend.png", cls: ".ct-kw-trample" },
      { id: "axe-throw", file: "tooltip_damage_spell_axe_throw.png", cls: ".ct-dmg" },
      { id: "reinforcements", file: "tooltip_summon_reinforcements.png", cls: ".ct-name" },
    ];
    const tip = page.locator("#cardTip");
    for (const s of shots) {
      await page.locator(`#bottomHand button.card[data-card-id='${s.id}']`).hover();
      await expect(tip).toBeVisible();
      await expect(tip.locator(s.cls)).toBeVisible();
      await tip.screenshot({ path: `${ARTIFACTS}/${s.file}` });
    }
  });
});
