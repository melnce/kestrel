"""py/compact_json.py: shortest f32 decimals that JSON-parse back as the same bits."""

from __future__ import annotations

import json
import math
import random
import struct
from pathlib import Path

import pytest

from compact_json import dumps_compact, main, shortest_f32


def _f32(x: float) -> float:
    return struct.unpack("<f", struct.pack("<f", x))[0]


def _bits(x: float) -> int:
    return struct.unpack("<I", struct.pack("<f", x))[0]


def _json_f32_bits(s: str) -> int:
    v = json.loads(s)
    return _bits(float(v))


def test_shortest_roundtrips_known_values():
    cases = [
        0.0,
        1.0,
        -1.0,
        0.1,
        -0.1,
        1 / 3,
        math.pi,
        1e-6,
        1e6,
        2.0**-10,
        2.0**16,
        0.0014772819122299552,
        -2.303339958190918,
    ]
    for x in cases:
        f = _f32(x)
        s = shortest_f32(f)
        assert _json_f32_bits(s) == _bits(f), (x, s, f)
        assert " " not in s
        assert "\n" not in s


def test_zero_and_integer_forms():
    assert shortest_f32(0.0) == "0"
    assert shortest_f32(1.0) == "1"
    assert shortest_f32(-2.0) == "-2"
    assert shortest_f32(16.0) == "16"


def test_shorter_than_17_digit_f64_dump():
    f = _f32(0.1)
    verbose = format(float(f), ".17g")
    compact = shortest_f32(f)
    assert len(compact) < len(verbose)
    assert _json_f32_bits(compact) == _bits(f)
    assert _json_f32_bits(verbose) == _bits(f)


def test_random_f32_bit_patterns_roundtrip():
    rng = random.Random(7)
    n = 0
    while n < 20_000:
        bits = rng.randrange(0, 2**32)
        f = struct.unpack("<f", struct.pack("<I", bits))[0]
        if math.isnan(f) or math.isinf(f):
            continue
        s = shortest_f32(f)
        assert _json_f32_bits(s) == _bits(f), (hex(bits), s, f)
        n += 1


def test_dumps_compact_no_indent_and_structure():
    obj = {
        "format_version": 1,
        "residual": True,
        "meta": {"name": "x", "ok": False, "n": None},
        "weights": {"b": [0.0, 0.1, -1.0]},
    }
    s = dumps_compact(obj)
    assert "\n" not in s
    assert " " not in s
    got = json.loads(s)
    assert got["format_version"] == 1
    assert got["residual"] is True
    assert got["meta"]["ok"] is False
    assert got["meta"]["n"] is None
    for a, b in zip(got["weights"]["b"], obj["weights"]["b"], strict=True):
        assert _bits(float(a)) == _bits(_f32(b))


def test_17_digit_member_dump_compacts_losslessly():
    """Mimic torch-style f32-as-f64 17-digit JSON, then compact."""
    weights = [_f32(x) for x in (0.1, -0.11277452856302261, 1 / 3, 1.0, 0.0)]
    verbose = json.dumps({"weights": {"b": [float(w) for w in weights]}})
    compact = dumps_compact(json.loads(verbose))
    assert len(compact) < len(verbose)
    got = json.loads(compact)["weights"]["b"]
    for a, w in zip(got, weights, strict=True):
        assert _bits(float(a)) == _bits(w)


def test_cli_rewrites_file(tmp_path: Path):
    src = tmp_path / "in.json"
    dest = tmp_path / "out.json"
    src.write_text(json.dumps({"w": [0.10000000149011612, 1.0]}, indent=2))
    main(["-o", str(dest), str(src)])
    text = dest.read_text().strip()
    assert "\n" not in text
    got = json.loads(text)
    assert _bits(float(got["w"][0])) == _bits(_f32(0.1))
    assert got["w"][1] == 1


def test_rejects_non_finite():
    with pytest.raises(ValueError, match="non-finite"):
        shortest_f32(float("nan"))
    with pytest.raises(ValueError, match="non-finite"):
        shortest_f32(float("inf"))
