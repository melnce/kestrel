"""Set-architecture export/load, weight sharing, and --init mixing refusals."""

from __future__ import annotations

import json
import tempfile
from pathlib import Path

import numpy as np
import pytest
import torch

from value_arch import (
    ARCH_FLAT,
    ARCH_SET,
    DENSE_LEN,
    IDS_LEN,
    LAYOUT_VERSION,
    N_BOARD,
    SET_HAND_DEFAULT,
    SET_LOC_DEFAULT,
    SET_UNIT_DEFAULT,
    SLOT_DENSE,
    SPACES_PER_LOC,
    SetValueNet,
    ValueNet,
    export_json,
    load_init,
    n_parameters,
    parse_arch_kind,
    set_trunk_in_dim,
)


def test_parse_arch_kind():
    assert parse_arch_kind({}) == ARCH_FLAT
    assert parse_arch_kind({"emb": 8}) == ARCH_FLAT
    assert parse_arch_kind({"kind": "flat"}) == ARCH_FLAT
    assert parse_arch_kind({"kind": "set"}) == ARCH_SET
    with pytest.raises(SystemExit):
        parse_arch_kind({"kind": "transformer"})


def test_flat_export_omits_kind():
    model = ValueNet(8, 4, [8, 4])
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "flat.json"
        export_json(model, [str(i) for i in range(8)], {"t": 1}, path)
        obj = json.loads(path.read_text(encoding="utf-8"))
    assert "kind" not in obj["arch"]
    assert parse_arch_kind(obj["arch"]) == ARCH_FLAT


def test_set_export_roundtrip_and_init_refuses_mix():
    torch.manual_seed(0)
    model = SetValueNet(8, 4, [8, 4], set_unit=8, set_loc=8, set_hand=8)
    rng = np.random.RandomState(0)
    dense = rng.randn(4, DENSE_LEN).astype(np.float32)
    ids = rng.randint(0, 8, size=(4, IDS_LEN), dtype=np.int64)
    model.eval()
    with torch.no_grad():
        p0 = model.predict_proba(torch.from_numpy(dense), torch.from_numpy(ids)).cpu().numpy()
    vocab = [str(i) for i in range(8)]
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "set.json"
        export_json(model, vocab, {"t": 1}, path)
        obj = json.loads(path.read_text(encoding="utf-8"))
        assert obj["arch"]["kind"] == ARCH_SET
        assert obj["arch"]["set_unit"] == 8
        assert "phi" in obj["weights"] and "omega" in obj["weights"]
        loaded = load_init(
            path,
            8,
            4,
            [8, 4],
            torch.device("cpu"),
            LAYOUT_VERSION,
            kind=ARCH_SET,
            set_unit=8,
            set_loc=8,
            set_hand=8,
        )
        with pytest.raises(SystemExit, match="do not mix architectures"):
            load_init(path, 8, 4, [8, 4], torch.device("cpu"), LAYOUT_VERSION, kind=ARCH_FLAT)
        flat_path = Path(tmp) / "flat.json"
        export_json(ValueNet(8, 4, [8, 4]), vocab, {}, flat_path)
        with pytest.raises(SystemExit, match="do not mix architectures"):
            load_init(
                flat_path,
                8,
                4,
                [8, 4],
                torch.device("cpu"),
                LAYOUT_VERSION,
                kind=ARCH_SET,
                set_unit=8,
                set_loc=8,
                set_hand=8,
            )
    loaded.eval()
    with torch.no_grad():
        p1 = loaded.predict_proba(torch.from_numpy(dense), torch.from_numpy(ids)).cpu().numpy()
    assert np.max(np.abs(p0 - p1)) < 1e-6


def test_set_same_location_permutation_invariant():
    """φ is shared; summing own spaces at a location is permutation-invariant."""
    torch.manual_seed(1)
    model = SetValueNet(8, 4, [8, 4], set_unit=8, set_loc=8, set_hand=8)
    rng = np.random.RandomState(2)
    dense = rng.randn(1, DENSE_LEN).astype(np.float32)
    ids = rng.randint(0, 8, size=(1, IDS_LEN), dtype=np.int64)
    # Swap own spaces 0 and 1 at location 0 (slots 0 and 1).
    d2 = dense.copy()
    i2 = ids.copy()
    d2[0, 0:SLOT_DENSE], d2[0, SLOT_DENSE : 2 * SLOT_DENSE] = (
        dense[0, SLOT_DENSE : 2 * SLOT_DENSE].copy(),
        dense[0, 0:SLOT_DENSE].copy(),
    )
    i2[0, 0], i2[0, 1] = ids[0, 1], ids[0, 0]
    model.eval()
    with torch.no_grad():
        p = model.predict_proba(torch.from_numpy(dense), torch.from_numpy(ids)).cpu().numpy()
        p2 = model.predict_proba(torch.from_numpy(d2), torch.from_numpy(i2)).cpu().numpy()
    assert np.max(np.abs(p - p2)) < 1e-6


def test_set_cross_location_swap_changes_output():
    torch.manual_seed(3)
    model = SetValueNet(8, 4, [8, 4], set_unit=8, set_loc=8, set_hand=8)
    rng = np.random.RandomState(4)
    dense = np.zeros((1, DENSE_LEN), dtype=np.float32)
    ids = np.zeros((1, IDS_LEN), dtype=np.int64)
    # Distinct units on loc 0 space 0 vs loc 1 space 0 (slots 0 and 3).
    ids[0, 0] = 3
    ids[0, 3] = 5
    dense[0, 0] = 1.0
    dense[0, 3 * SLOT_DENSE] = 1.0
    d2 = dense.copy()
    i2 = ids.copy()
    d2[0, 0:SLOT_DENSE], d2[0, 3 * SLOT_DENSE : 4 * SLOT_DENSE] = (
        dense[0, 3 * SLOT_DENSE : 4 * SLOT_DENSE].copy(),
        dense[0, 0:SLOT_DENSE].copy(),
    )
    i2[0, 0], i2[0, 3] = ids[0, 3], ids[0, 0]
    model.eval()
    with torch.no_grad():
        p = model.predict_proba(torch.from_numpy(dense), torch.from_numpy(ids)).item()
        p2 = model.predict_proba(torch.from_numpy(d2), torch.from_numpy(i2)).item()
    assert abs(p - p2) > 1e-6


def test_empty_slots_still_run_through_phi():
    """Id-0 / zero dense slots are encoded; a φ bias on empty still moves the logit."""
    model = SetValueNet(8, 4, [2], set_unit=4, set_loc=4, set_hand=4)
    with torch.no_grad():
        model.phi[0].weight.zero_()
        model.phi[0].bias.zero_()
        model.phi[1].weight.zero_()
        model.phi[1].bias.copy_(torch.tensor([1.0, 0.0, 0.0, 0.0]))
        model.psi[0].weight.zero_()
        model.psi[0].bias.zero_()
        model.psi[0].weight[0, 0] = 1.0  # attends to own-φ dim 0
        for layer in model.layers:
            layer.weight.zero_()
            layer.bias.zero_()
        model.layers[0].weight[0, 0] = 1.0
        model.layers[-1].weight[0, 0] = 1.0
    dense = torch.zeros(1, DENSE_LEN)
    ids = torch.zeros(1, IDS_LEN, dtype=torch.int64)
    model.eval()
    with torch.no_grad():
        z = model.forward(dense, ids).item()
    # 3 empty own slots at loc 0 → own sum φ_0 = 3; ψ_0[0] = relu(3); trunk ≈ 3
    assert z == pytest.approx(3.0, abs=1e-4)


def test_set_trunk_in_dim_defaults():
    assert set_trunk_in_dim(8, SET_LOC_DEFAULT, SET_HAND_DEFAULT) == 424
    assert SPACES_PER_LOC * 2 * 3 == N_BOARD
    model = SetValueNet(8, 8, [16, 8])
    assert n_parameters(model) > 0
    assert model.kind == ARCH_SET
