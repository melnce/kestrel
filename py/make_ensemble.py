"""Join value-net json files into an inline {"ensemble": [...]} file."""

from __future__ import annotations

import argparse
import json
from pathlib import Path


def write_ensemble(members: list[Path], out: Path) -> None:
    if not members:
        raise SystemExit("empty ensemble: pass at least one member json")
    objs = []
    for path in members:
        path = Path(path)
        obj = json.loads(path.read_text())
        if isinstance(obj, dict) and "ensemble" in obj:
            raise SystemExit(f"nested ensemble: {path}")
        objs.append(obj)
    Path(out).write_text(json.dumps({"ensemble": objs}, indent=2) + "\n")


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(
        description="Write an inline {\"ensemble\": [member, ...]} net json."
    )
    p.add_argument("members", nargs="+", type=Path, help="member net json files")
    p.add_argument("-o", "--output", required=True, type=Path)
    args = p.parse_args(argv)
    write_ensemble(args.members, args.output)


if __name__ == "__main__":
    main()
