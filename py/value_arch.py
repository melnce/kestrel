"""Value-net architecture shared by train_value.py. Must match engine/src/bot/net.rs."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

N_BOARD = 18
N_LOC = 3
N_HAND = 10
N_DECK = 30
N_GY = 40
N_LEG = 2
N_BAGS = 4
SLOT_DENSE = 18
LOC_DENSE = 8
HAND_DENSE = 4
GLOBAL_DENSE = 18
DENSE_LEN = N_BOARD * SLOT_DENSE + N_LOC * LOC_DENSE + N_HAND * HAND_DENSE + GLOBAL_DENSE
IDS_LEN = N_BOARD + N_LOC + N_HAND + N_DECK + N_GY + N_GY + N_LEG
LAYOUT_VERSION = 1
FORMAT_VERSION = 1

ID_BOARD = 0
ID_LOC = N_BOARD
ID_HAND = ID_LOC + N_LOC
ID_DECK = ID_HAND + N_HAND
ID_OWN_GY = ID_DECK + N_DECK
ID_OPP_GY = ID_OWN_GY + N_GY
ID_LEG = ID_OPP_GY + N_GY


def in_dim(e: int) -> int:
    return (
        N_BOARD * (e + SLOT_DENSE)
        + N_LOC * (e + LOC_DENSE)
        + N_HAND * (e + HAND_DENSE)
        + N_BAGS * e
        + GLOBAL_DENSE
    )


def _map_ids(ids: torch.Tensor, v: int) -> torch.Tensor:
    ids = ids.long()
    return torch.where((ids < 0) | (ids >= v), torch.ones_like(ids), ids)


class ValueNet(nn.Module):
    def __init__(self, vocab_n: int, emb: int, hidden: list[int]):
        super().__init__()
        if not hidden:
            raise ValueError("hidden must be non-empty")
        self.vocab_n = vocab_n
        self.emb = emb
        self.hidden = list(hidden)
        self.emb_board = nn.Embedding(vocab_n, emb)
        self.emb_loc = nn.Embedding(vocab_n, emb)
        self.emb_hand = nn.Embedding(vocab_n, emb)
        self.emb_deck = nn.Embedding(vocab_n, emb)
        self.emb_own_gy = nn.Embedding(vocab_n, emb)
        self.emb_opp_gy = nn.Embedding(vocab_n, emb)
        self.emb_leg = nn.Embedding(vocab_n, emb)
        dims = [in_dim(emb)] + list(hidden) + [1]
        self.layers = nn.ModuleList(nn.Linear(a, b) for a, b in zip(dims, dims[1:]))

    def _bag(self, table: nn.Embedding, ids: torch.Tensor, sl: slice) -> torch.Tensor:
        tok = _map_ids(ids[:, sl], self.vocab_n)
        e = table(tok)
        mask = (tok != 0).unsqueeze(-1).to(e.dtype)
        return (e * mask).sum(dim=1)

    def concat_x(self, dense: torch.Tensor, ids: torch.Tensor) -> torch.Tensor:
        ids = _map_ids(ids, self.vocab_n)
        dense = dense.float()
        parts: list[torch.Tensor] = []
        d = 0
        for s in range(N_BOARD):
            e = self.emb_board(ids[:, ID_BOARD + s])
            feat = dense[:, d : d + SLOT_DENSE]
            d += SLOT_DENSE
            parts.append(torch.cat([e, feat], dim=1))
        for s in range(N_LOC):
            e = self.emb_loc(ids[:, ID_LOC + s])
            feat = dense[:, d : d + LOC_DENSE]
            d += LOC_DENSE
            parts.append(torch.cat([e, feat], dim=1))
        for s in range(N_HAND):
            e = self.emb_hand(ids[:, ID_HAND + s])
            feat = dense[:, d : d + HAND_DENSE]
            d += HAND_DENSE
            parts.append(torch.cat([e, feat], dim=1))
        parts.append(self._bag(self.emb_deck, ids, slice(ID_DECK, ID_DECK + N_DECK)))
        parts.append(self._bag(self.emb_own_gy, ids, slice(ID_OWN_GY, ID_OWN_GY + N_GY)))
        parts.append(self._bag(self.emb_opp_gy, ids, slice(ID_OPP_GY, ID_OPP_GY + N_GY)))
        parts.append(self._bag(self.emb_leg, ids, slice(ID_LEG, ID_LEG + N_LEG)))
        parts.append(dense[:, d:])
        return torch.cat(parts, dim=1)

    def forward(self, dense: torch.Tensor, ids: torch.Tensor) -> torch.Tensor:
        x = self.concat_x(dense, ids)
        for i, layer in enumerate(self.layers):
            x = layer(x)
            if i + 1 < len(self.layers):
                x = F.relu(x)
        return x.squeeze(-1)

    def predict_proba(self, dense: torch.Tensor, ids: torch.Tensor) -> torch.Tensor:
        return torch.sigmoid(self.forward(dense, ids))


def layout_dict() -> dict:
    return {
        "layout_version": LAYOUT_VERSION,
        "dense_len": DENSE_LEN,
        "ids_len": IDS_LEN,
        "n_board": N_BOARD,
        "n_loc": N_LOC,
        "n_hand": N_HAND,
        "n_deck": N_DECK,
        "n_gy": N_GY,
        "n_leg": N_LEG,
        "n_bags": N_BAGS,
        "n_slots": N_BOARD + N_LOC + N_HAND,
        "slot_dense": SLOT_DENSE,
        "loc_dense": LOC_DENSE,
        "hand_dense": HAND_DENSE,
        "global_dense": GLOBAL_DENSE,
        "id_board": ID_BOARD,
        "id_loc": ID_LOC,
        "id_hand": ID_HAND,
        "id_deck": ID_DECK,
        "id_own_gy": ID_OWN_GY,
        "id_opp_gy": ID_OPP_GY,
        "id_leg": ID_LEG,
        "dense_board": 0,
        "dense_loc": N_BOARD * SLOT_DENSE,
        "dense_hand": N_BOARD * SLOT_DENSE + N_LOC * LOC_DENSE,
        "dense_global": N_BOARD * SLOT_DENSE + N_LOC * LOC_DENSE + N_HAND * HAND_DENSE,
    }


def export_json(model: ValueNet, vocab: list[str], meta: dict, path: Path) -> None:
    weights = {
        "emb_board": model.emb_board.weight.detach().cpu().tolist(),
        "emb_loc": model.emb_loc.weight.detach().cpu().tolist(),
        "emb_hand": model.emb_hand.weight.detach().cpu().tolist(),
        "emb_deck": model.emb_deck.weight.detach().cpu().tolist(),
        "emb_own_gy": model.emb_own_gy.weight.detach().cpu().tolist(),
        "emb_opp_gy": model.emb_opp_gy.weight.detach().cpu().tolist(),
        "emb_leg": model.emb_leg.weight.detach().cpu().tolist(),
        "layers": [
            {
                "w": layer.weight.detach().cpu().tolist(),
                "b": layer.bias.detach().cpu().tolist(),
            }
            for layer in model.layers
        ],
    }
    obj = {
        "format_version": FORMAT_VERSION,
        "encoding": layout_dict(),
        "vocab": vocab,
        "arch": {"emb": model.emb, "hidden": model.hidden},
        "weights": weights,
        "meta": meta,
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj), encoding="utf-8")


def load_init(path: Path, vocab_n: int, emb: int, hidden: list[int], device: torch.device) -> ValueNet:
    obj = json.loads(path.read_text(encoding="utf-8"))
    arch = obj["arch"]
    if arch["emb"] != emb or list(arch["hidden"]) != list(hidden):
        raise SystemExit(
            f"--init arch emb={arch['emb']} hidden={arch['hidden']} "
            f"does not match --emb {emb} --hidden {hidden}"
        )
    if len(obj["vocab"]) != vocab_n:
        raise SystemExit(
            f"--init vocab {len(obj['vocab'])} != data vocab {vocab_n}"
        )
    model = ValueNet(vocab_n, emb, hidden)
    w = obj["weights"]
    with torch.no_grad():
        model.emb_board.weight.copy_(torch.tensor(w["emb_board"]))
        model.emb_loc.weight.copy_(torch.tensor(w["emb_loc"]))
        model.emb_hand.weight.copy_(torch.tensor(w["emb_hand"]))
        model.emb_deck.weight.copy_(torch.tensor(w["emb_deck"]))
        model.emb_own_gy.weight.copy_(torch.tensor(w["emb_own_gy"]))
        model.emb_opp_gy.weight.copy_(torch.tensor(w["emb_opp_gy"]))
        model.emb_leg.weight.copy_(torch.tensor(w["emb_leg"]))
        for layer, spec in zip(model.layers, w["layers"]):
            layer.weight.copy_(torch.tensor(spec["w"]))
            layer.bias.copy_(torch.tensor(spec["b"]))
    return model.to(device)


def roc_auc(y: np.ndarray, p: np.ndarray) -> float:
    y = np.asarray(y, dtype=np.float64)
    p = np.asarray(p, dtype=np.float64)
    mask = (y == 0.0) | (y == 1.0)
    y, p = y[mask], p[mask]
    n_pos = int((y == 1.0).sum())
    n_neg = int((y == 0.0).sum())
    if n_pos == 0 or n_neg == 0:
        return float("nan")
    order = np.argsort(p, kind="mergesort")
    scores = p[order]
    y = y[order]
    ranks = np.arange(1, len(y) + 1, dtype=np.float64)
    i = 0
    n = len(scores)
    while i < n:
        j = i
        while j + 1 < n and scores[j + 1] == scores[i]:
            j += 1
        ranks[i : j + 1] = ranks[i : j + 1].mean()
        i = j + 1
    u = ranks[y == 1.0].sum() - n_pos * (n_pos + 1) / 2.0
    return float(u / (n_pos * n_neg))


def log_loss(y: np.ndarray, p: np.ndarray) -> float:
    p = np.clip(np.asarray(p, dtype=np.float64), 1e-7, 1 - 1e-7)
    y = np.asarray(y, dtype=np.float64)
    return float(-(y * np.log(p) + (1 - y) * np.log(1 - p)).mean())


def brier(y: np.ndarray, p: np.ndarray) -> float:
    return float(np.mean((np.asarray(p) - np.asarray(y)) ** 2))


def accuracy(y: np.ndarray, p: np.ndarray) -> float:
    return float(np.mean((np.asarray(p) >= 0.5) == (np.asarray(y) >= 0.5)))
