"""Join value-net json files into an inline {"ensemble": [...]} file."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from compact_json import dumps_compact


def write_ensemble(members: list[Path], out: Path, pretty: bool = False) -> None:
    if not members:
        raise SystemExit("empty ensemble: pass at least one member json")
    objs = []
    for path in members:
        path = Path(path)
        obj = json.loads(path.read_text())
        if isinstance(obj, dict) and "ensemble" in obj:
            raise SystemExit(f"nested ensemble: {path}")
        objs.append(obj)
    wrapped = {"ensemble": objs}
    text = json.dumps(wrapped, indent=2) + "\n" if pretty else dumps_compact(wrapped) + "\n"
    Path(out).write_text(text)


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(
        description="Write an inline {\"ensemble\": [member, ...]} net json."
    )
    p.add_argument("members", nargs="+", type=Path, help="member net json files")
    p.add_argument("-o", "--output", required=True, type=Path)
    p.add_argument(
        "--pretty",
        action="store_true",
        help="indent=2 and 17-digit floats (default: compact shortest f32, no indent)",
    )
    args = p.parse_args(argv)
    write_ensemble(args.members, args.output, pretty=args.pretty)


if __name__ == "__main__":
    main()
