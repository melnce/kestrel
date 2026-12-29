"""py/make_ensemble.py writes inline {"ensemble": [...]} json."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from make_ensemble import main, write_ensemble


def _net(name: str, extra: dict | None = None) -> dict:
    obj = {
        "format_version": 1,
        "meta": {"name": name},
        "vocab": ["", "<unknown>", "<unrevealed>"],
        "weights": {"b": [0.0]},
    }
    if extra:
        obj.update(extra)
    return obj


def test_write_ensemble_copies_members_verbatim(tmp_path: Path):
    a = _net("a", {"residual": True})
    b = _net("b")
    pa = tmp_path / "a.json"
    pb = tmp_path / "b.json"
    pa.write_text(json.dumps(a, indent=2))
    pb.write_text(json.dumps(b, indent=2))
    out = tmp_path / "ens.json"
    write_ensemble([pa, pb], out)
    got = json.loads(out.read_text())
    assert list(got.keys()) == ["ensemble"]
    assert got["ensemble"] == [a, b]


def test_cli_writes_output(tmp_path: Path):
    a = _net("one")
    b = _net("two")
    pa = tmp_path / "one.json"
    pb = tmp_path / "two.json"
    pa.write_text(json.dumps(a))
    pb.write_text(json.dumps(b))
    out = tmp_path / "out.json"
    main(["-o", str(out), str(pa), str(pb)])
    text = out.read_text()
    assert "\n " not in text
    got = json.loads(text)
    assert got["ensemble"] == [a, b]


def test_pretty_keeps_indent(tmp_path: Path):
    a = _net("one")
    pa = tmp_path / "one.json"
    pa.write_text(json.dumps(a))
    out = tmp_path / "out.json"
    main(["--pretty", "-o", str(out), str(pa)])
    text = out.read_text()
    assert text.startswith("{\n  ")
    assert json.loads(text)["ensemble"] == [a]


def test_rejects_empty_and_nested(tmp_path: Path):
    out = tmp_path / "ens.json"
    with pytest.raises(SystemExit):
        write_ensemble([], out)
    nested = tmp_path / "nested.json"
    nested.write_text(json.dumps({"ensemble": [_net("x")]}))
    with pytest.raises(SystemExit, match="nested"):
        write_ensemble([nested], out)
