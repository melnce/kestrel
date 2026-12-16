#!/usr/bin/env python3
"""Validate authored cards and locations.

Checks, per object:
  1. the closed schema (schema/cards.schema.json);
  2. every `printed` is a whitespace-normalised substring of the object's `text`
     (Game Start lines live in legendary_power, so gameStart.printed is checked
     against the data file's legendary_power instead);
  3. card ids named by effects (`card`, `into`) exist among authored cards or
     the fetched data (warning only while the pool is partial);
  4. stats and text match origins-data/cards.json for the same id (the data
     file is the fact source; authored files carry structure).

Usage: python3 -I tools/validate.py [files...]   (default: cards/**/*.json)
"""
import json
import os
import re
import sys
from pathlib import Path

import jsonschema

ROOT = Path(__file__).resolve().parent.parent
DATA = Path(os.environ.get("CARD_DATA", ROOT.parent / "origins-data"))


def norm(s):
    return re.sub(r"\s+", " ", (s or "").replace("’", "'")).strip()


def walk(x, key=None):
    if isinstance(x, dict):
        for k, v in x.items():
            yield k, v
            yield from walk(v, k)
    elif isinstance(x, list):
        for v in x:
            yield from walk(v, key)


def main(argv):
    schema = json.loads((ROOT / "schema" / "cards.schema.json").read_text())
    validator = jsonschema.Draft202012Validator(schema)
    files = [Path(a) for a in argv] or sorted((ROOT / "cards").rglob("*.json"))
    facts = {}
    if (DATA / "cards.json").exists():
        for c in json.loads((DATA / "cards.json").read_text())["cards"]:
            facts[c["id"]] = c
    objs = []
    for f in files:
        d = json.loads(f.read_text())
        objs += [(f, o) for o in (d if isinstance(d, list) else [d])]
    known = {o["id"] for _, o in objs} | set(facts)
    errors = warnings = 0
    for f, o in objs:
        where = f"{f.name}:{o.get('id')}"
        for e in sorted(validator.iter_errors(o), key=lambda e: e.path):
            errors += 1
            print(f"ERROR {where}: schema at /{'/'.join(map(str, e.absolute_path))}: {e.message[:200]}")
        text = norm(o.get("text"))
        fact = facts.get(o.get("id"))
        gs_text = norm(fact.get("legendary_power")) if fact else ""
        for k, v in walk(o):
            if k == "printed":
                pass
        # printed checks
        def check_printed(node, against, label):
            nonlocal errors
            p = norm(node.get("printed"))
            if p and p not in against:
                errors += 1
                print(f"ERROR {where}: {label} printed not in text: {p!r}")
        for a in o.get("abilities", []):
            check_printed(a, text, "ability")
        if "spell" in o:
            check_printed(o["spell"], text, "spell")
        if "gameStart" in o:
            check_printed(o["gameStart"], gs_text or norm(o["gameStart"]["printed"]), "gameStart")
        for k, v in walk(o):
            if k in ("card", "into") and isinstance(v, str) and v not in known:
                warnings += 1
                print(f"WARN  {where}: unknown card id {v!r}")
        if fact and o.get("kind"):
            for a, b in (("cost", "cost"), ("power", "power"), ("health", "health")):
                fv = fact.get(b)
                fv = None if fv in ("$undefined", "None") else fv  # OriginsMeta's empty marker
                if fv is None:
                    continue  # unpublished cost/power/health (e.g. Billy Goat Gruff token)
                if o.get(a) != fv:
                    errors += 1
                    print(f"ERROR {where}: {a}={o.get(a)} but data says {fact.get(b)}")
            if norm(o.get("text")) != norm(fact.get("text") if fact.get("text") != "None" else ""):
                warnings += 1
                print(f"WARN  {where}: text differs from data")
    print(f"{len(objs)} objects, {errors} errors, {warnings} warnings")
    return 1 if errors else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
