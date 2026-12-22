"""Tests for parse_datagen in loop.py."""

from __future__ import annotations

import pytest

from loop import parse_datagen

OLD_LINE = (
    "24000 games, 469875 samples, 0 truncated, 4 shards in 18000.00s "
    "(1.33 games/s, 26.1 samples/s)"
)

NEW_LINE = (
    "24000 games, 469875 samples, 0 truncated, 0 budget_hits, max_triggers 332 "
    "in 4 shards, 18000.00s (1.33 games/s, 26.1 samples/s)"
)


def test_parse_datagen_old_format():
    stats = parse_datagen(OLD_LINE + "\n")
    assert stats == {
        "games": 24000,
        "samples": 469875,
        "truncated": 0,
        "budget_hits": None,
        "max_triggers": None,
        "shards": 4,
        "games_per_s": 1.33,
        "samples_per_s": 26.1,
    }


def test_parse_datagen_new_format():
    stats = parse_datagen(NEW_LINE + "\n")
    assert stats == {
        "games": 24000,
        "samples": 469875,
        "truncated": 0,
        "budget_hits": 0,
        "max_triggers": 332,
        "shards": 4,
        "games_per_s": 1.33,
        "samples_per_s": 26.1,
    }


def test_parse_datagen_new_format_in_multiline_output():
    text = "datagen games=...\n" + NEW_LINE + "\n"
    stats = parse_datagen(text)
    assert stats["budget_hits"] == 0
    assert stats["max_triggers"] == 332


def test_parse_datagen_with_explored_suffix():
    line = NEW_LINE.replace("samples/s)", "samples/s), 12 explored")
    stats = parse_datagen(line + "\n")
    assert stats["samples"] == 469875
    assert stats["shards"] == 4