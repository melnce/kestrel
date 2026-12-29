"""Write net JSON with the shortest decimal that round-trips as f32.

JSON parsers (Python json, serde_json) read numbers as f64; Rust then casts
with `as f32`. This module emits the shortest decimal whose f64 parse, then
f32 cast, recovers the same f32 bits. No indentation or extra spaces.

    python py/compact_json.py in.json -o out.json
"""

from __future__ import annotations

import argparse
import json
import math
import struct
from pathlib import Path
from typing import Any


def _pack_f32(x: float) -> bytes:
    return struct.pack("<f", float(x))


def shortest_f32(x: float) -> str:
    """Shortest JSON number that parses (f64) then casts to this value's f32 bits."""
    packed = _pack_f32(x)
    f = struct.unpack("<f", packed)[0]
    if math.isnan(f) or math.isinf(f):
        raise ValueError(f"non-finite f32 cannot be JSON: {x}")

    def roundtrips(s: str) -> bool:
        try:
            v = json.loads(s)
        except json.JSONDecodeError:
            return False
        if not isinstance(v, (int, float)) or isinstance(v, bool):
            return False
        return _pack_f32(float(v)) == packed

    if f == 0.0:
        if math.copysign(1.0, f) < 0:
            for cand in ("-0", "-0.0"):
                if roundtrips(cand):
                    return cand
        return "0"

    sign = "-" if f < 0 else ""
    af = abs(f)
    if af.is_integer() and af <= 2**24:
        cand = sign + str(int(af))
        if roundtrips(cand):
            return cand

    best: str | None = None
    for n in range(1, 10):
        cand = sign + format(af, f".{n}g")
        if roundtrips(cand):
            best = cand
            break
    if best is None:
        best = sign + format(af, ".9g")
        if not roundtrips(best):
            best = sign + format(af, ".17g")
            if not roundtrips(best):
                raise ValueError(f"no JSON decimal round-trips f32 {f!r}")
    return best


def dumps_compact(obj: Any) -> str:
    """JSON with no indent/spaces; every number is `shortest_f32` (or an int)."""
    chunks: list[str] = []

    def write(x: Any) -> None:
        if x is None:
            chunks.append("null")
        elif x is True:
            chunks.append("true")
        elif x is False:
            chunks.append("false")
        elif isinstance(x, str):
            chunks.append(json.dumps(x, ensure_ascii=False))
        elif isinstance(x, int) and not isinstance(x, bool):
            chunks.append(str(x))
        elif isinstance(x, float):
            chunks.append(shortest_f32(x))
        elif isinstance(x, list):
            chunks.append("[")
            for i, item in enumerate(x):
                if i:
                    chunks.append(",")
                write(item)
            chunks.append("]")
        elif isinstance(x, dict):
            chunks.append("{")
            for i, (k, v) in enumerate(x.items()):
                if i:
                    chunks.append(",")
                chunks.append(json.dumps(str(k), ensure_ascii=False))
                chunks.append(":")
                write(v)
            chunks.append("}")
        else:
            raise TypeError(f"cannot compact {type(x).__name__}")

    write(obj)
    return "".join(chunks)


def compact_file(src: Path, dest: Path) -> None:
    obj = json.loads(Path(src).read_text())
    Path(dest).write_text(dumps_compact(obj) + "\n")


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(
        description="Rewrite JSON with shortest f32 decimals and no indentation."
    )
    p.add_argument("input", type=Path)
    p.add_argument("-o", "--output", required=True, type=Path)
    args = p.parse_args(argv)
    compact_file(args.input, args.output)


if __name__ == "__main__":
    main()
