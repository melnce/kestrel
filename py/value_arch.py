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
N_BAGS_V4 = 5
SLOT_DENSE = 18
LOC_DENSE = 8
HAND_DENSE_V2 = 4
HAND_DENSE = 6
HAND_POWER_DELTA = 4
HAND_HEALTH_DELTA = 5
OPP_HAND_DENSE = 3
OPP_HAND_PRESENT = 0
OPP_HAND_POWER_DELTA = 1
OPP_HAND_HEALTH_DELTA = 2
GLOBAL_DENSE_V1 = 18
N_ALIGN = 3
N_BOARD_TRIG = 5
N_ENABLER = 3
N_TRIG = 30
N_KIND = 2
SYNERGY_PUBLIC = N_ALIGN + N_BOARD_TRIG + N_ALIGN + N_BOARD_TRIG
PRIVATE_SYNERGY_DENSE = N_ENABLER + N_TRIG + N_ALIGN + N_KIND
SYNERGY_DENSE = SYNERGY_PUBLIC + PRIVATE_SYNERGY_DENSE
GLOBAL_DENSE = GLOBAL_DENSE_V1 + SYNERGY_DENSE
GLOBAL_DENSE_V4 = GLOBAL_DENSE + PRIVATE_SYNERGY_DENSE
DENSE_LEN_V1 = N_BOARD * SLOT_DENSE + N_LOC * LOC_DENSE + N_HAND * HAND_DENSE_V2 + GLOBAL_DENSE_V1
DENSE_LEN_V2 = N_BOARD * SLOT_DENSE + N_LOC * LOC_DENSE + N_HAND * HAND_DENSE_V2 + GLOBAL_DENSE
DENSE_LEN = (
    N_BOARD * SLOT_DENSE
    + N_LOC * LOC_DENSE
    + N_HAND * HAND_DENSE
    + N_HAND * OPP_HAND_DENSE
    + GLOBAL_DENSE
)
DENSE_LEN_V4 = (
    N_BOARD * SLOT_DENSE
    + N_LOC * LOC_DENSE
    + N_HAND * HAND_DENSE
    + N_HAND * HAND_DENSE
    + GLOBAL_DENSE_V4
)
IDS_LEN_V2 = N_BOARD + N_LOC + N_HAND + N_DECK + N_GY + N_GY + N_LEG
IDS_LEN = N_BOARD + N_LOC + N_HAND + N_HAND + N_DECK + N_GY + N_GY + N_LEG
IDS_LEN_V4 = N_BOARD + N_LOC + N_HAND + N_HAND + N_DECK + N_DECK + N_GY + N_GY + N_LEG
LAYOUT_VERSION = 3
LAYOUT_VERSION_V1 = 1
LAYOUT_VERSION_V2 = 2
LAYOUT_VERSION_V4 = 4
FORMAT_VERSION = 1
EVAL_V1 = "eval_v1"
EVAL_V2 = "eval_v2"
ARCH_FLAT = "flat"
ARCH_SET = "set"
ARCH_SET2 = "set2"
SET_UNIT_DEFAULT = 32
SET_LOC_DEFAULT = 64
SET_HAND_DEFAULT = 32
SET_PAIR_DEFAULT = 32
# Board: me then opponent, location-major then space (engine/src/bot/encode.rs).
SPACES_PER_LOC = N_BOARD // (2 * N_LOC)

ID_BOARD = 0
ID_LOC = N_BOARD
ID_HAND = ID_LOC + N_LOC
ID_OPP_HAND = ID_HAND + N_HAND
ID_DECK_V2 = ID_HAND + N_HAND
ID_DECK = ID_OPP_HAND + N_HAND
ID_OPP_DECK = ID_DECK + N_DECK
ID_OWN_GY_V2 = ID_DECK_V2 + N_DECK
ID_OWN_GY = ID_DECK + N_DECK
ID_OWN_GY_V4 = ID_OPP_DECK + N_DECK
ID_OPP_GY_V2 = ID_OWN_GY_V2 + N_GY
ID_OPP_GY = ID_OWN_GY + N_GY
ID_OPP_GY_V4 = ID_OWN_GY_V4 + N_GY
ID_LEG_V2 = ID_OPP_GY_V2 + N_GY
ID_LEG = ID_OPP_GY + N_GY
ID_LEG_V4 = ID_OPP_GY_V4 + N_GY
DENSE_HAND = N_BOARD * SLOT_DENSE + N_LOC * LOC_DENSE
DENSE_OPP_HAND = DENSE_HAND + N_HAND * HAND_DENSE
DENSE_GLOBAL = DENSE_OPP_HAND + N_HAND * OPP_HAND_DENSE
DENSE_GLOBAL_V4 = DENSE_OPP_HAND + N_HAND * HAND_DENSE


def hand_dense_for(layout: int) -> int:
    if layout in (LAYOUT_VERSION_V1, LAYOUT_VERSION_V2):
        return HAND_DENSE_V2
    if layout in (LAYOUT_VERSION, LAYOUT_VERSION_V4):
        return HAND_DENSE
    raise ValueError(f"unknown layout_version {layout}")


def opp_hand_dense_for(layout: int) -> int:
    if layout in (LAYOUT_VERSION_V1, LAYOUT_VERSION_V2):
        return 0
    if layout == LAYOUT_VERSION:
        return OPP_HAND_DENSE
    if layout == LAYOUT_VERSION_V4:
        return HAND_DENSE
    raise ValueError(f"unknown layout_version {layout}")


def n_opp_hand_for(layout: int) -> int:
    if layout in (LAYOUT_VERSION_V1, LAYOUT_VERSION_V2):
        return 0
    if layout in (LAYOUT_VERSION, LAYOUT_VERSION_V4):
        return N_HAND
    raise ValueError(f"unknown layout_version {layout}")


def n_bags_for(layout: int) -> int:
    if layout == LAYOUT_VERSION_V4:
        return N_BAGS_V4
    if layout in (LAYOUT_VERSION_V1, LAYOUT_VERSION_V2, LAYOUT_VERSION):
        return N_BAGS
    raise ValueError(f"unknown layout_version {layout}")


def dense_len_for(layout: int) -> int:
    if layout == LAYOUT_VERSION_V1:
        return DENSE_LEN_V1
    if layout == LAYOUT_VERSION_V2:
        return DENSE_LEN_V2
    if layout == LAYOUT_VERSION:
        return DENSE_LEN
    if layout == LAYOUT_VERSION_V4:
        return DENSE_LEN_V4
    raise ValueError(f"unknown layout_version {layout}")


def ids_len_for(layout: int) -> int:
    if layout in (LAYOUT_VERSION_V1, LAYOUT_VERSION_V2):
        return IDS_LEN_V2
    if layout == LAYOUT_VERSION:
        return IDS_LEN
    if layout == LAYOUT_VERSION_V4:
        return IDS_LEN_V4
    raise ValueError(f"unknown layout_version {layout}")


def global_dense_for(layout: int) -> int:
    if layout == LAYOUT_VERSION_V1:
        return GLOBAL_DENSE_V1
    if layout in (LAYOUT_VERSION_V2, LAYOUT_VERSION):
        return GLOBAL_DENSE
    if layout == LAYOUT_VERSION_V4:
        return GLOBAL_DENSE_V4
    raise ValueError(f"unknown layout_version {layout}")


def id_offsets(layout: int) -> tuple[int, int | None, int, int, int, int]:
    """hand, opp_hand (None if absent), deck, own_gy, opp_gy, leg."""
    if layout == LAYOUT_VERSION_V4:
        return ID_HAND, ID_OPP_HAND, ID_DECK, ID_OWN_GY_V4, ID_OPP_GY_V4, ID_LEG_V4
    if layout == LAYOUT_VERSION:
        return ID_HAND, ID_OPP_HAND, ID_DECK, ID_OWN_GY, ID_OPP_GY, ID_LEG
    if layout in (LAYOUT_VERSION_V1, LAYOUT_VERSION_V2):
        return ID_HAND, None, ID_DECK_V2, ID_OWN_GY_V2, ID_OPP_GY_V2, ID_LEG_V2
    raise ValueError(f"unknown layout_version {layout}")


def join_layout4(
    me_dense: np.ndarray,
    me_ids: np.ndarray,
    opp_dense: np.ndarray,
    opp_ids: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Layout-4 row of `me` from the two layout-3 rows of `me` and the opponent."""
    dense = np.zeros(DENSE_LEN_V4, dtype=np.float32)
    ids = np.zeros(IDS_LEN_V4, dtype=np.int64)
    me_dense = np.asarray(me_dense)
    me_ids = np.asarray(me_ids)
    opp_dense = np.asarray(opp_dense)
    opp_ids = np.asarray(opp_ids)
    dense[:DENSE_OPP_HAND] = me_dense[:DENSE_OPP_HAND]
    ids[:ID_OPP_HAND] = me_ids[:ID_OPP_HAND]
    ids[ID_OPP_HAND : ID_OPP_HAND + N_HAND] = opp_ids[ID_HAND : ID_HAND + N_HAND]
    dense[DENSE_OPP_HAND : DENSE_OPP_HAND + N_HAND * HAND_DENSE] = opp_dense[
        DENSE_HAND : DENSE_HAND + N_HAND * HAND_DENSE
    ]
    ids[ID_DECK : ID_DECK + N_DECK] = me_ids[ID_DECK : ID_DECK + N_DECK]
    ids[ID_OPP_DECK : ID_OPP_DECK + N_DECK] = opp_ids[ID_DECK : ID_DECK + N_DECK]
    ids[ID_OWN_GY_V4 : ID_OWN_GY_V4 + N_GY] = me_ids[ID_OWN_GY : ID_OWN_GY + N_GY]
    ids[ID_OPP_GY_V4 : ID_OPP_GY_V4 + N_GY] = me_ids[ID_OPP_GY : ID_OPP_GY + N_GY]
    ids[ID_LEG_V4 : ID_LEG_V4 + N_LEG] = me_ids[ID_LEG : ID_LEG + N_LEG]
    dense[DENSE_GLOBAL_V4 : DENSE_GLOBAL_V4 + GLOBAL_DENSE] = me_dense[
        DENSE_GLOBAL : DENSE_GLOBAL + GLOBAL_DENSE
    ]
    priv0 = DENSE_GLOBAL + GLOBAL_DENSE_V1 + SYNERGY_PUBLIC
    dense[DENSE_GLOBAL_V4 + GLOBAL_DENSE : DENSE_LEN_V4] = opp_dense[
        priv0 : priv0 + PRIVATE_SYNERGY_DENSE
    ]
    return dense, ids


def join_layout4_batch(
    me_dense: np.ndarray,
    me_ids: np.ndarray,
    opp_dense: np.ndarray,
    opp_ids: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Batched [`join_layout4`]. Inputs are (B, F)."""
    me_dense = np.asarray(me_dense, dtype=np.float32)
    me_ids = np.asarray(me_ids, dtype=np.int64)
    opp_dense = np.asarray(opp_dense, dtype=np.float32)
    opp_ids = np.asarray(opp_ids, dtype=np.int64)
    b = int(me_dense.shape[0])
    dense = np.zeros((b, DENSE_LEN_V4), dtype=np.float32)
    ids = np.zeros((b, IDS_LEN_V4), dtype=np.int64)
    dense[:, :DENSE_OPP_HAND] = me_dense[:, :DENSE_OPP_HAND]
    ids[:, :ID_OPP_HAND] = me_ids[:, :ID_OPP_HAND]
    ids[:, ID_OPP_HAND : ID_OPP_HAND + N_HAND] = opp_ids[:, ID_HAND : ID_HAND + N_HAND]
    dense[:, DENSE_OPP_HAND : DENSE_OPP_HAND + N_HAND * HAND_DENSE] = opp_dense[
        :, DENSE_HAND : DENSE_HAND + N_HAND * HAND_DENSE
    ]
    ids[:, ID_DECK : ID_DECK + N_DECK] = me_ids[:, ID_DECK : ID_DECK + N_DECK]
    ids[:, ID_OPP_DECK : ID_OPP_DECK + N_DECK] = opp_ids[:, ID_DECK : ID_DECK + N_DECK]
    ids[:, ID_OWN_GY_V4 : ID_OWN_GY_V4 + N_GY] = me_ids[:, ID_OWN_GY : ID_OWN_GY + N_GY]
    ids[:, ID_OPP_GY_V4 : ID_OPP_GY_V4 + N_GY] = me_ids[:, ID_OPP_GY : ID_OPP_GY + N_GY]
    ids[:, ID_LEG_V4 : ID_LEG_V4 + N_LEG] = me_ids[:, ID_LEG : ID_LEG + N_LEG]
    dense[:, DENSE_GLOBAL_V4 : DENSE_GLOBAL_V4 + GLOBAL_DENSE] = me_dense[
        :, DENSE_GLOBAL : DENSE_GLOBAL + GLOBAL_DENSE
    ]
    priv0 = DENSE_GLOBAL + GLOBAL_DENSE_V1 + SYNERGY_PUBLIC
    dense[:, DENSE_GLOBAL_V4 + GLOBAL_DENSE : DENSE_LEN_V4] = opp_dense[
        :, priv0 : priv0 + PRIVATE_SYNERGY_DENSE
    ]
    return dense, ids


def uses_features(layout: int) -> bool:
    return layout >= LAYOUT_VERSION_V2


def in_dim(e: int, layout: int = LAYOUT_VERSION) -> int:
    g = global_dense_for(layout)
    hd = hand_dense_for(layout)
    n_opp = n_opp_hand_for(layout)
    ohd = opp_hand_dense_for(layout)
    bags = n_bags_for(layout)
    return (
        N_BOARD * (e + SLOT_DENSE)
        + N_LOC * (e + LOC_DENSE)
        + N_HAND * (e + hd)
        + n_opp * (e + ohd)
        + bags * e
        + g
    )


def set_trunk_in_dim(
    e: int,
    set_loc: int,
    set_hand: int,
    layout: int = LAYOUT_VERSION,
) -> int:
    """Trunk concat width for the set architecture. Matches encode.rs."""
    n_opp = n_opp_hand_for(layout)
    g = global_dense_for(layout)
    loc_part = N_LOC * set_loc
    hand_part = 2 * set_hand
    opp_part = 2 * set_hand if n_opp else 0
    return loc_part + hand_part + opp_part + n_bags_for(layout) * e + g


def parse_arch_kind(arch: dict | None) -> str:
    if not arch:
        return ARCH_FLAT
    k = arch.get("kind")
    if k is None or k == ARCH_FLAT:
        return ARCH_FLAT
    if k == ARCH_SET:
        return ARCH_SET
    if k == ARCH_SET2:
        return ARCH_SET2
    raise SystemExit(f"arch.kind {k!r} unknown (want flat, set, or set2)")


def is_set_kind(kind: str) -> bool:
    return kind in (ARCH_SET, ARCH_SET2)


def n_parameters(model: nn.Module) -> int:
    return int(sum(p.numel() for p in model.parameters()))


def v3_inserted_x_cols(e: int) -> list[int]:
    """Concatenated-x indices of the new v3 own-hand deltas and opp-hand block."""
    hd = HAND_DENSE
    ohd = OPP_HAND_DENSE
    base = N_BOARD * (e + SLOT_DENSE) + N_LOC * (e + LOC_DENSE)
    cols: list[int] = []
    for i in range(N_HAND):
        slot = base + i * (e + hd)
        cols.append(slot + e + HAND_POWER_DELTA)
        cols.append(slot + e + HAND_HEALTH_DELTA)
    opp0 = base + N_HAND * (e + hd)
    cols.extend(range(opp0, opp0 + N_HAND * (e + ohd)))
    return cols


def expand_w1_v2_to_v3(weight: np.ndarray, e: int) -> np.ndarray:
    """Insert zero input columns into the first linear layer at the new v3 fields.

    `weight` is `[out, in_v2]`. The result is `[out, in_v3]`. New columns are
    own-hand power/health deltas and the whole opponent-hand block (embeddings
    plus present/delta dense). All other weights are copied, so a migrated net
    matches the v2 net on any state (the new columns contribute 0).
    """
    w = np.asarray(weight, dtype=np.float32)
    if w.ndim != 2:
        raise ValueError(f"W1 must be 2-d, got {w.shape}")
    out, inn_v2 = w.shape
    inn_v2_want = in_dim(e, LAYOUT_VERSION_V2)
    inn_v3 = in_dim(e, LAYOUT_VERSION)
    if inn_v2 != inn_v2_want:
        raise ValueError(f"v2 W1 in_dim {inn_v2} != {inn_v2_want} (emb={e})")
    inserted = set(v3_inserted_x_cols(e))
    w3 = np.zeros((out, inn_v3), dtype=np.float32)
    src = 0
    for dst in range(inn_v3):
        if dst in inserted:
            continue
        w3[:, dst] = w[:, src]
        src += 1
    if src != inn_v2:
        raise ValueError(f"v2→v3 W1 copied {src} cols, expected {inn_v2}")
    return w3


def dense_v2_to_v3(dense_v2: np.ndarray) -> np.ndarray:
    """Insert own-hand delta zeros and a zero opponent-hand block."""
    d = np.asarray(dense_v2, dtype=np.float32)
    if d.ndim != 2 or d.shape[1] != DENSE_LEN_V2:
        raise ValueError(f"v2 dense shape {d.shape}, expected (*, {DENSE_LEN_V2})")
    n = d.shape[0]
    out = np.zeros((n, DENSE_LEN), dtype=np.float32)
    hand0 = DENSE_HAND
    out[:, :hand0] = d[:, :hand0]
    for i in range(N_HAND):
        src = hand0 + i * HAND_DENSE_V2
        dst = hand0 + i * HAND_DENSE
        out[:, dst : dst + HAND_DENSE_V2] = d[:, src : src + HAND_DENSE_V2]
    g2 = hand0 + N_HAND * HAND_DENSE_V2
    g3 = DENSE_GLOBAL
    out[:, g3:] = d[:, g2:]
    return out


def ids_v2_to_v3(ids_v2: np.ndarray) -> np.ndarray:
    """Insert ten zero opponent-hand id slots after own hand."""
    d = np.asarray(ids_v2)
    if d.ndim != 2 or d.shape[1] != IDS_LEN_V2:
        raise ValueError(f"v2 ids shape {d.shape}, expected (*, {IDS_LEN_V2})")
    out = np.zeros((d.shape[0], IDS_LEN), dtype=d.dtype)
    out[:, :ID_OPP_HAND] = d[:, :ID_DECK_V2]
    out[:, ID_DECK:] = d[:, ID_DECK_V2:]
    return out


def can_migrate_layout(init_layout: int, data_layout: int) -> bool:
    if init_layout == data_layout:
        return True
    return init_layout == LAYOUT_VERSION_V2 and data_layout == LAYOUT_VERSION


def _map_ids(ids: torch.Tensor, v: int) -> torch.Tensor:
    ids = ids.long()
    return torch.where((ids < 0) | (ids >= v), torch.ones_like(ids), ids)


def _apply_id_dropout(ids: torch.Tensor, p: float, training: bool) -> torch.Tensor:
    if not training or p <= 0:
        return ids
    drop = (torch.rand(ids.shape, device=ids.device) < p) & (ids != 0)
    return torch.where(drop, torch.ones_like(ids), ids)


def _feat_rows(table: torch.Tensor, orig_ids: torch.Tensor) -> torch.Tensor:
    v = table.shape[0]
    idx = orig_ids.long()
    valid = (idx > 0) & (idx < v)
    idx = torch.where(valid, idx, torch.zeros_like(idx))
    feat = table[idx]
    return feat * valid.unsqueeze(-1).to(feat.dtype)


def _init_embed_tables(
    module: nn.Module,
    vocab_n: int,
    emb: int,
    hidden: list[int],
    layout_version: int,
    f_card: int,
    f_loc: int,
) -> None:
    """Shared embedding tables, W_f, feature buffers, residual flags."""
    if not hidden:
        raise ValueError("hidden must be non-empty")
    module.vocab_n = vocab_n
    module.emb = emb
    module.hidden = list(hidden)
    module.layout_version = int(layout_version)
    module.f_card = int(f_card)
    module.f_loc = int(f_loc)
    module.emb_board = nn.Embedding(vocab_n, emb)
    module.emb_loc = nn.Embedding(vocab_n, emb)
    module.emb_hand = nn.Embedding(vocab_n, emb)
    module.emb_deck = nn.Embedding(vocab_n, emb)
    module.emb_opp_deck = (
        nn.Embedding(vocab_n, emb) if layout_version >= LAYOUT_VERSION_V4 else None
    )
    module.emb_own_gy = nn.Embedding(vocab_n, emb)
    module.emb_opp_gy = nn.Embedding(vocab_n, emb)
    module.emb_leg = nn.Embedding(vocab_n, emb)
    module.W_f_card = nn.Linear(f_card, emb, bias=False) if f_card > 0 else None
    module.W_f_loc = nn.Linear(f_loc, emb, bias=False) if f_loc > 0 else None
    if f_card > 0:
        module.register_buffer("card_feat_table", torch.zeros(vocab_n, f_card))
    else:
        module.register_buffer("card_feat_table", torch.zeros(vocab_n, 1))
    if f_loc > 0:
        module.register_buffer("loc_feat_table", torch.zeros(vocab_n, f_loc))
    else:
        module.register_buffer("loc_feat_table", torch.zeros(vocab_n, 1))
    module.card_feat_names = []
    module.loc_feat_names = []
    module.residual = False
    # Missing residual_base on load is eval_v1 (the eval existing residual nets
    # were trained against). train_value.py overwrites this from shard metadata.
    module.residual_base = EVAL_V1


class ValueNet(nn.Module):
    kind = ARCH_FLAT

    def __init__(
        self,
        vocab_n: int,
        emb: int,
        hidden: list[int],
        layout_version: int = LAYOUT_VERSION,
        f_card: int = 0,
        f_loc: int = 0,
    ):
        super().__init__()
        if layout_version >= LAYOUT_VERSION_V4:
            raise ValueError(
                "layout 4 (full view) does not support --arch flat; use --arch set"
            )
        _init_embed_tables(self, vocab_n, emb, hidden, layout_version, f_card, f_loc)
        dims = [in_dim(emb, self.layout_version)] + list(hidden) + [1]
        self.layers = nn.ModuleList(nn.Linear(a, b) for a, b in zip(dims, dims[1:]))

    def zero_last_layer(self) -> None:
        """Untrained residual net equals the hand eval (logit 0 + logit(hand))."""
        last = self.layers[-1]
        nn.init.zeros_(last.weight)
        nn.init.zeros_(last.bias)

    def set_feature_tables(
        self,
        card: np.ndarray | None,
        loc: np.ndarray | None,
        card_names: list[str] | None = None,
        loc_names: list[str] | None = None,
    ) -> None:
        if card is not None and self.f_card > 0:
            t = torch.as_tensor(np.asarray(card, dtype=np.float32))
            if t.shape != (self.vocab_n, self.f_card):
                raise ValueError(
                    f"card_features shape {tuple(t.shape)} != {(self.vocab_n, self.f_card)}"
                )
            self.register_buffer("card_feat_table", t)
        if loc is not None and self.f_loc > 0:
            t = torch.as_tensor(np.asarray(loc, dtype=np.float32))
            if t.shape != (self.vocab_n, self.f_loc):
                raise ValueError(
                    f"loc_features shape {tuple(t.shape)} != {(self.vocab_n, self.f_loc)}"
                )
            self.register_buffer("loc_feat_table", t)
        if card_names is not None:
            self.card_feat_names = list(card_names)
        if loc_names is not None:
            self.loc_feat_names = list(loc_names)

    def _slot(self, table: nn.Embedding, ids: torch.Tensor, feats: torch.Tensor, wf: nn.Linear | None) -> torch.Tensor:
        e = table(ids)
        if wf is not None:
            e = e + wf(feats)
        return e

    def _bag(
        self,
        table: nn.Embedding,
        ids: torch.Tensor,
        orig: torch.Tensor,
        feats_table: torch.Tensor,
        wf: nn.Linear | None,
        sl: slice,
    ) -> torch.Tensor:
        tok = _map_ids(ids[:, sl], self.vocab_n)
        e = table(tok)
        if wf is not None:
            feat = _feat_rows(feats_table, orig[:, sl])
            e = e + wf(feat)
        mask = (tok != 0).unsqueeze(-1).to(e.dtype)
        return (e * mask).sum(dim=1)

    def concat_x(self, dense: torch.Tensor, ids: torch.Tensor, id_dropout: float = 0.0) -> torch.Tensor:
        orig = _map_ids(ids, self.vocab_n)
        dropped = _apply_id_dropout(orig, id_dropout, self.training)
        dropped = _map_ids(dropped, self.vocab_n)
        dense = dense.float()
        use_card = self.W_f_card is not None and self.f_card > 0
        use_loc = self.W_f_loc is not None and self.f_loc > 0
        parts: list[torch.Tensor] = []
        d = 0
        for s in range(N_BOARD):
            feat = _feat_rows(self.card_feat_table, orig[:, ID_BOARD + s]) if use_card else None
            e = self._slot(
                self.emb_board,
                dropped[:, ID_BOARD + s],
                feat if feat is not None else dropped.new_zeros(dropped.size(0), 1),
                self.W_f_card if use_card else None,
            )
            feat_d = dense[:, d : d + SLOT_DENSE]
            d += SLOT_DENSE
            parts.append(torch.cat([e, feat_d], dim=1))
        for s in range(N_LOC):
            feat = _feat_rows(self.loc_feat_table, orig[:, ID_LOC + s]) if use_loc else None
            e = self._slot(
                self.emb_loc,
                dropped[:, ID_LOC + s],
                feat if feat is not None else dropped.new_zeros(dropped.size(0), 1),
                self.W_f_loc if use_loc else None,
            )
            feat_d = dense[:, d : d + LOC_DENSE]
            d += LOC_DENSE
            parts.append(torch.cat([e, feat_d], dim=1))
        id_hand, id_opp_hand, id_deck, id_own_gy, id_opp_gy, id_leg = id_offsets(self.layout_version)
        hd = hand_dense_for(self.layout_version)
        for s in range(N_HAND):
            feat = _feat_rows(self.card_feat_table, orig[:, id_hand + s]) if use_card else None
            e = self._slot(
                self.emb_hand,
                dropped[:, id_hand + s],
                feat if feat is not None else dropped.new_zeros(dropped.size(0), 1),
                self.W_f_card if use_card else None,
            )
            feat_d = dense[:, d : d + hd]
            d += hd
            parts.append(torch.cat([e, feat_d], dim=1))
        n_opp = n_opp_hand_for(self.layout_version)
        ohd = opp_hand_dense_for(self.layout_version)
        if n_opp and id_opp_hand is not None:
            for s in range(n_opp):
                feat = (
                    _feat_rows(self.card_feat_table, orig[:, id_opp_hand + s]) if use_card else None
                )
                e = self._slot(
                    self.emb_hand,
                    dropped[:, id_opp_hand + s],
                    feat if feat is not None else dropped.new_zeros(dropped.size(0), 1),
                    self.W_f_card if use_card else None,
                )
                feat_d = dense[:, d : d + ohd]
                d += ohd
                parts.append(torch.cat([e, feat_d], dim=1))
        parts.append(
            self._bag(
                self.emb_deck,
                dropped,
                orig,
                self.card_feat_table,
                self.W_f_card if use_card else None,
                slice(id_deck, id_deck + N_DECK),
            )
        )
        parts.append(
            self._bag(
                self.emb_own_gy,
                dropped,
                orig,
                self.card_feat_table,
                self.W_f_card if use_card else None,
                slice(id_own_gy, id_own_gy + N_GY),
            )
        )
        parts.append(
            self._bag(
                self.emb_opp_gy,
                dropped,
                orig,
                self.card_feat_table,
                self.W_f_card if use_card else None,
                slice(id_opp_gy, id_opp_gy + N_GY),
            )
        )
        parts.append(
            self._bag(
                self.emb_leg,
                dropped,
                orig,
                self.card_feat_table,
                self.W_f_card if use_card else None,
                slice(id_leg, id_leg + N_LEG),
            )
        )
        parts.append(dense[:, d:])
        return torch.cat(parts, dim=1)

    def forward(self, dense: torch.Tensor, ids: torch.Tensor, id_dropout: float = 0.0) -> torch.Tensor:
        x = self.concat_x(dense, ids, id_dropout=id_dropout)
        for i, layer in enumerate(self.layers):
            x = layer(x)
            if i + 1 < len(self.layers):
                x = F.relu(x)
        return x.squeeze(-1)

    def predict_proba(
        self,
        dense: torch.Tensor,
        ids: torch.Tensor,
        hand_eval: torch.Tensor | None = None,
    ) -> torch.Tensor:
        z = self.forward(dense, ids, id_dropout=0.0)
        if self.residual:
            if hand_eval is None:
                raise ValueError("residual net requires hand_eval")
            z = z + logit_prob_t(hand_eval.to(z.device, dtype=z.dtype))
        return torch.sigmoid(z)


def _linear_specs(modules: nn.ModuleList) -> list[dict]:
    return [
        {
            "w": layer.weight.detach().cpu().tolist(),
            "b": layer.bias.detach().cpu().tolist(),
        }
        for layer in modules
    ]


def _copy_linear_specs(modules: nn.ModuleList, specs: list) -> None:
    if len(modules) != len(specs):
        raise ValueError(f"layer count {len(modules)} != {len(specs)}")
    for layer, spec in zip(modules, specs):
        layer.weight.copy_(torch.tensor(spec["w"]))
        layer.bias.copy_(torch.tensor(spec["b"]))


class SetValueNet(ValueNet):
    """Deep-Sets value net: shared per-unit / per-location / per-hand encoders.

    Empty board and hand slots (id 0 / zeros from encode.rs) still run through
    the shared encoders φ / χ / ω. They are not masked out.
    """

    kind = ARCH_SET

    def __init__(
        self,
        vocab_n: int,
        emb: int,
        hidden: list[int],
        layout_version: int = LAYOUT_VERSION,
        f_card: int = 0,
        f_loc: int = 0,
        set_unit: int = SET_UNIT_DEFAULT,
        set_loc: int = SET_LOC_DEFAULT,
        set_hand: int = SET_HAND_DEFAULT,
        set_pair: int | None = None,
    ):
        nn.Module.__init__(self)
        if layout_version >= LAYOUT_VERSION_V4 and set_pair is not None:
            raise ValueError(
                "layout 4 (full view) does not support --arch set2; use --arch set"
            )
        _init_embed_tables(self, vocab_n, emb, hidden, layout_version, f_card, f_loc)
        if set_unit < 1 or set_loc < 1 or set_hand < 1:
            raise ValueError("set_unit, set_loc, set_hand must be >= 1")
        self.set_unit = int(set_unit)
        self.set_loc = int(set_loc)
        self.set_hand = int(set_hand)
        hd = hand_dense_for(self.layout_version)
        ohd = opp_hand_dense_for(self.layout_version)
        n_opp = n_opp_hand_for(self.layout_version)
        u = self.set_unit
        # φ: [card_emb (+ W_f), slot_dense] → Linear → ReLU → Linear → ReLU
        self.phi = nn.ModuleList(
            [
                nn.Linear(emb + SLOT_DENSE, u),
                nn.Linear(u, u),
            ]
        )
        # set:  ψ input [sum φ own, sum φ opp, loc_emb, loc_dense]
        # set2: ψ input [sum/max φ own, sum/max φ opp, sum/max ρ, loc_emb, loc_dense]
        if set_pair is not None:
            if set_pair < 1:
                raise ValueError("set_pair must be >= 1")
            self.set_pair = int(set_pair)
            self.rho = nn.ModuleList([nn.Linear(2 * u, self.set_pair)])
            psi_in = 4 * u + 2 * self.set_pair + emb + LOC_DENSE
        else:
            self.set_pair = 0
            self.rho = None
            psi_in = 2 * u + emb + LOC_DENSE
        self.psi = nn.ModuleList([nn.Linear(psi_in, self.set_loc)])
        # χ: [card_emb, hand_dense] → Linear → ReLU; pool sum+max
        self.chi = nn.ModuleList([nn.Linear(emb + hd, self.set_hand)])
        # Layout 4 uses χ for both hands; ω is layout-3 only.
        self.omega = (
            nn.ModuleList([nn.Linear(emb + ohd, self.set_hand)])
            if n_opp and self.layout_version < LAYOUT_VERSION_V4
            else None
        )
        dims = [set_trunk_in_dim(emb, self.set_loc, self.set_hand, self.layout_version)]
        dims.extend(self.hidden)
        dims.append(1)
        self.layers = nn.ModuleList(nn.Linear(a, b) for a, b in zip(dims, dims[1:]))

    def _card_emb(
        self,
        table: nn.Embedding,
        orig: torch.Tensor,
        dropped: torch.Tensor,
        use_card: bool,
    ) -> torch.Tensor:
        feat = _feat_rows(self.card_feat_table, orig) if use_card else dropped.new_zeros(
            dropped.size(0), 1
        )
        return self._slot(table, dropped, feat, self.W_f_card if use_card else None)

    def _loc_emb(
        self,
        orig: torch.Tensor,
        dropped: torch.Tensor,
        use_loc: bool,
    ) -> torch.Tensor:
        feat = _feat_rows(self.loc_feat_table, orig) if use_loc else dropped.new_zeros(
            dropped.size(0), 1
        )
        return self._slot(
            self.emb_loc, dropped, feat, self.W_f_loc if use_loc else None
        )

    def _psi_loc_in(
        self,
        phi: torch.Tensor,
        loc: int,
        loc_emb: torch.Tensor,
        feat_d: torch.Tensor,
    ) -> torch.Tensor:
        """ψ input at one location: [sum φ own, sum φ opp, loc_emb, loc_dense]."""
        own = phi[:, loc * SPACES_PER_LOC : (loc + 1) * SPACES_PER_LOC].sum(dim=1)
        opp0 = N_LOC * SPACES_PER_LOC + loc * SPACES_PER_LOC
        opp = phi[:, opp0 : opp0 + SPACES_PER_LOC].sum(dim=1)
        return torch.cat([own, opp, loc_emb, feat_d], dim=1)

    def concat_x(self, dense: torch.Tensor, ids: torch.Tensor, id_dropout: float = 0.0) -> torch.Tensor:
        """Set trunk input (not the flat concatenated-x). Used by tests."""
        return self._set_parts(dense, ids, id_dropout=id_dropout)[0]

    def _set_parts(
        self,
        dense: torch.Tensor,
        ids: torch.Tensor,
        id_dropout: float = 0.0,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        orig = _map_ids(ids, self.vocab_n)
        dropped = _apply_id_dropout(orig, id_dropout, self.training)
        dropped = _map_ids(dropped, self.vocab_n)
        dense = dense.float()
        use_card = self.W_f_card is not None and self.f_card > 0
        use_loc = self.W_f_loc is not None and self.f_loc > 0
        bsz = dense.size(0)
        d = 0
        phi_in = []
        for s in range(N_BOARD):
            e = self._card_emb(
                self.emb_board,
                orig[:, ID_BOARD + s],
                dropped[:, ID_BOARD + s],
                use_card,
            )
            feat_d = dense[:, d : d + SLOT_DENSE]
            d += SLOT_DENSE
            phi_in.append(torch.cat([e, feat_d], dim=1))
        phi_in = torch.stack(phi_in, dim=1)
        h = F.relu(self.phi[0](phi_in))
        phi = F.relu(self.phi[1](h))

        loc_out = []
        id_hand, id_opp_hand, id_deck, id_own_gy, id_opp_gy, id_leg = id_offsets(
            self.layout_version
        )
        for loc in range(N_LOC):
            e = self._loc_emb(
                orig[:, ID_LOC + loc],
                dropped[:, ID_LOC + loc],
                use_loc,
            )
            feat_d = dense[:, d : d + LOC_DENSE]
            d += LOC_DENSE
            loc_in = self._psi_loc_in(phi, loc, e, feat_d)
            loc_out.append(F.relu(self.psi[0](loc_in)))
        loc_cat = torch.cat(loc_out, dim=1)

        hd = hand_dense_for(self.layout_version)
        chi_in = []
        for s in range(N_HAND):
            e = self._card_emb(
                self.emb_hand,
                orig[:, id_hand + s],
                dropped[:, id_hand + s],
                use_card,
            )
            feat_d = dense[:, d : d + hd]
            d += hd
            chi_in.append(torch.cat([e, feat_d], dim=1))
        chi = F.relu(self.chi[0](torch.stack(chi_in, dim=1)))
        hand_pool = torch.cat([chi.sum(dim=1), chi.amax(dim=1)], dim=1)

        parts = [loc_cat, hand_pool]
        n_opp = n_opp_hand_for(self.layout_version)
        ohd = opp_hand_dense_for(self.layout_version)
        if n_opp and id_opp_hand is not None:
            opp_in = []
            for s in range(n_opp):
                e = self._card_emb(
                    self.emb_hand,
                    orig[:, id_opp_hand + s],
                    dropped[:, id_opp_hand + s],
                    use_card,
                )
                feat_d = dense[:, d : d + ohd]
                d += ohd
                opp_in.append(torch.cat([e, feat_d], dim=1))
            stacked = torch.stack(opp_in, dim=1)
            if self.layout_version >= LAYOUT_VERSION_V4:
                opp_h = F.relu(self.chi[0](stacked))
            elif self.omega is not None:
                opp_h = F.relu(self.omega[0](stacked))
            else:
                opp_h = None
            if opp_h is not None:
                parts.append(torch.cat([opp_h.sum(dim=1), opp_h.amax(dim=1)], dim=1))

        bags = [
            self._bag(
                self.emb_deck,
                dropped,
                orig,
                self.card_feat_table,
                self.W_f_card if use_card else None,
                slice(id_deck, id_deck + N_DECK),
            ),
        ]
        if self.layout_version >= LAYOUT_VERSION_V4 and self.emb_opp_deck is not None:
            bags.append(
                self._bag(
                    self.emb_opp_deck,
                    dropped,
                    orig,
                    self.card_feat_table,
                    self.W_f_card if use_card else None,
                    slice(ID_OPP_DECK, ID_OPP_DECK + N_DECK),
                )
            )
        bags.extend(
            [
                self._bag(
                    self.emb_own_gy,
                    dropped,
                    orig,
                    self.card_feat_table,
                    self.W_f_card if use_card else None,
                    slice(id_own_gy, id_own_gy + N_GY),
                ),
                self._bag(
                    self.emb_opp_gy,
                    dropped,
                    orig,
                    self.card_feat_table,
                    self.W_f_card if use_card else None,
                    slice(id_opp_gy, id_opp_gy + N_GY),
                ),
                self._bag(
                    self.emb_leg,
                    dropped,
                    orig,
                    self.card_feat_table,
                    self.W_f_card if use_card else None,
                    slice(id_leg, id_leg + N_LEG),
                ),
            ]
        )
        parts.extend(bags)
        parts.append(dense[:, d:])
        x = torch.cat(parts, dim=1)
        want = set_trunk_in_dim(self.emb, self.set_loc, self.set_hand, self.layout_version)
        if x.size(1) != want:
            raise RuntimeError(f"set trunk in_dim {x.size(1)} != {want} (batch {bsz})")
        return x, phi

    def forward(self, dense: torch.Tensor, ids: torch.Tensor, id_dropout: float = 0.0) -> torch.Tensor:
        x, _phi = self._set_parts(dense, ids, id_dropout=id_dropout)
        for i, layer in enumerate(self.layers):
            x = layer(x)
            if i + 1 < len(self.layers):
                x = F.relu(x)
        return x.squeeze(-1)


class SetValueNet2(SetValueNet):
    """Set architecture plus pairwise own-vs-opponent ρ and max pooling.

    ψ input per location:
    [sum φ own, max φ own, sum φ opp, max φ opp,
     sum_ij ρ(φ_own_i, φ_opp_j), max_ij ρ(φ_own_i, φ_opp_j),
     loc_emb, loc_dense]
    with ρ(a, b) = ReLU(Linear([a, b])), width set_pair, shared across pairs.
    Empty slots still run through φ and through all 9 ρ pairs.
    """

    kind = ARCH_SET2

    def __init__(
        self,
        vocab_n: int,
        emb: int,
        hidden: list[int],
        layout_version: int = LAYOUT_VERSION,
        f_card: int = 0,
        f_loc: int = 0,
        set_unit: int = SET_UNIT_DEFAULT,
        set_loc: int = SET_LOC_DEFAULT,
        set_hand: int = SET_HAND_DEFAULT,
        set_pair: int = SET_PAIR_DEFAULT,
    ):
        if layout_version >= LAYOUT_VERSION_V4:
            raise ValueError(
                "layout 4 (full view) does not support --arch set2; use --arch set"
            )
        super().__init__(
            vocab_n,
            emb,
            hidden,
            layout_version=layout_version,
            f_card=f_card,
            f_loc=f_loc,
            set_unit=set_unit,
            set_loc=set_loc,
            set_hand=set_hand,
            set_pair=set_pair,
        )

    def _psi_loc_in(
        self,
        phi: torch.Tensor,
        loc: int,
        loc_emb: torch.Tensor,
        feat_d: torch.Tensor,
    ) -> torch.Tensor:
        own_slots = phi[:, loc * SPACES_PER_LOC : (loc + 1) * SPACES_PER_LOC]
        opp0 = N_LOC * SPACES_PER_LOC + loc * SPACES_PER_LOC
        opp_slots = phi[:, opp0 : opp0 + SPACES_PER_LOC]
        own_sum = own_slots.sum(dim=1)
        own_max = own_slots.amax(dim=1)
        opp_sum = opp_slots.sum(dim=1)
        opp_max = opp_slots.amax(dim=1)
        # 9 pairs, i own × j opp, order (i, j) = (0,0), (0,1), (0,2), (1,0), ...
        bsz, nsp, u = own_slots.shape
        a = own_slots.unsqueeze(2).expand(bsz, nsp, nsp, u).reshape(bsz, nsp * nsp, u)
        b = opp_slots.unsqueeze(1).expand(bsz, nsp, nsp, u).reshape(bsz, nsp * nsp, u)
        rho = F.relu(self.rho[0](torch.cat([a, b], dim=-1)))
        rho_sum = rho.sum(dim=1)
        rho_max = rho.amax(dim=1)
        return torch.cat(
            [own_sum, own_max, opp_sum, opp_max, rho_sum, rho_max, loc_emb, feat_d],
            dim=1,
        )


def layout_dict(layout_version: int = LAYOUT_VERSION) -> dict:
    g = global_dense_for(layout_version)
    dlen = dense_len_for(layout_version)
    hd = hand_dense_for(layout_version)
    n_opp = n_opp_hand_for(layout_version)
    ohd = opp_hand_dense_for(layout_version)
    _, id_opp_hand, id_deck, id_own_gy, id_opp_gy, id_leg = id_offsets(layout_version)
    dense_hand = DENSE_HAND
    out = {
        "layout_version": layout_version,
        "dense_len": dlen,
        "ids_len": ids_len_for(layout_version),
        "n_board": N_BOARD,
        "n_loc": N_LOC,
        "n_hand": N_HAND,
        "n_opp_hand": n_opp,
        "n_deck": N_DECK,
        "n_gy": N_GY,
        "n_leg": N_LEG,
        "n_bags": n_bags_for(layout_version),
        "n_slots": N_BOARD + N_LOC + N_HAND + n_opp,
        "slot_dense": SLOT_DENSE,
        "loc_dense": LOC_DENSE,
        "hand_dense": hd,
        "opp_hand_dense": ohd,
        "global_dense": g,
        "id_board": ID_BOARD,
        "id_loc": ID_LOC,
        "id_hand": ID_HAND,
        "id_deck": id_deck,
        "id_own_gy": id_own_gy,
        "id_opp_gy": id_opp_gy,
        "id_leg": id_leg,
        "dense_board": 0,
        "dense_loc": N_BOARD * SLOT_DENSE,
        "dense_hand": dense_hand,
        "dense_global": dense_hand + N_HAND * hd + n_opp * ohd,
    }
    if id_opp_hand is not None:
        out["id_opp_hand"] = id_opp_hand
        out["dense_opp_hand"] = DENSE_OPP_HAND
    if layout_version >= LAYOUT_VERSION_V4:
        out["id_opp_deck"] = ID_OPP_DECK
    return out


def export_json(model: ValueNet, vocab: list[str], meta: dict, path: Path) -> None:
    weights = {
        "emb_board": model.emb_board.weight.detach().cpu().tolist(),
        "emb_loc": model.emb_loc.weight.detach().cpu().tolist(),
        "emb_hand": model.emb_hand.weight.detach().cpu().tolist(),
        "emb_deck": model.emb_deck.weight.detach().cpu().tolist(),
        "emb_own_gy": model.emb_own_gy.weight.detach().cpu().tolist(),
        "emb_opp_gy": model.emb_opp_gy.weight.detach().cpu().tolist(),
        "emb_leg": model.emb_leg.weight.detach().cpu().tolist(),
    }
    if getattr(model, "emb_opp_deck", None) is not None:
        weights["emb_opp_deck"] = model.emb_opp_deck.weight.detach().cpu().tolist()
    weights["layers"] = _linear_specs(model.layers)
    if model.W_f_card is not None:
        weights["W_f_card"] = model.W_f_card.weight.detach().cpu().tolist()
    if model.W_f_loc is not None:
        weights["W_f_loc"] = model.W_f_loc.weight.detach().cpu().tolist()
    kind = getattr(model, "kind", ARCH_FLAT)
    if is_set_kind(kind):
        weights["phi"] = _linear_specs(model.phi)
        weights["psi"] = _linear_specs(model.psi)
        weights["chi"] = _linear_specs(model.chi)
        if model.omega is not None:
            weights["omega"] = _linear_specs(model.omega)
        if kind == ARCH_SET2:
            weights["rho"] = _linear_specs(model.rho)
    arch = {"emb": model.emb, "hidden": model.hidden}
    # Flat nets omit kind (or may load kind: "flat") so existing JSON stays bit-identical.
    if kind == ARCH_SET:
        arch["kind"] = ARCH_SET
        arch["set_unit"] = model.set_unit
        arch["set_loc"] = model.set_loc
        arch["set_hand"] = model.set_hand
    elif kind == ARCH_SET2:
        arch["kind"] = ARCH_SET2
        arch["set_unit"] = model.set_unit
        arch["set_loc"] = model.set_loc
        arch["set_hand"] = model.set_hand
        arch["set_pair"] = model.set_pair
    if model.f_card:
        arch["f_card"] = model.f_card
    if model.f_loc:
        arch["f_loc"] = model.f_loc
    obj = {
        "format_version": FORMAT_VERSION,
        "encoding": layout_dict(model.layout_version),
        "vocab": vocab,
        "arch": arch,
        "weights": weights,
        "meta": meta,
    }
    if model.residual:
        obj["residual"] = True
        obj["residual_base"] = model.residual_base or EVAL_V1
    if model.card_feat_names or model.loc_feat_names:
        obj["features"] = {"card": model.card_feat_names, "loc": model.loc_feat_names}
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj), encoding="utf-8")


def load_net_json(
    path: Path,
    device: torch.device,
    layout_version: int,
    vocab_n: int,
) -> ValueNet:
    """Load a net.json using the architecture stored in the file (flat / set / set2, residual)."""
    obj = json.loads(path.read_text(encoding="utf-8"))
    arch = obj["arch"]
    kind = parse_arch_kind(arch)
    emb = int(arch["emb"])
    hidden = [int(x) for x in arch["hidden"]]
    return load_init(
        path,
        vocab_n,
        emb,
        hidden,
        device,
        layout_version,
        kind=kind,
        set_unit=int(arch.get("set_unit", SET_UNIT_DEFAULT)),
        set_loc=int(arch.get("set_loc", SET_LOC_DEFAULT)),
        set_hand=int(arch.get("set_hand", SET_HAND_DEFAULT)),
        set_pair=int(arch.get("set_pair", SET_PAIR_DEFAULT)),
    )


def load_init(
    path: Path,
    vocab_n: int,
    emb: int,
    hidden: list[int],
    device: torch.device,
    layout_version: int,
    *,
    kind: str = ARCH_FLAT,
    set_unit: int = SET_UNIT_DEFAULT,
    set_loc: int = SET_LOC_DEFAULT,
    set_hand: int = SET_HAND_DEFAULT,
    set_pair: int = SET_PAIR_DEFAULT,
) -> ValueNet:
    obj = json.loads(path.read_text(encoding="utf-8"))
    init_layout = int(obj.get("encoding", {}).get("layout_version", LAYOUT_VERSION_V1))
    migrate_v2_to_v3 = init_layout == LAYOUT_VERSION_V2 and layout_version == LAYOUT_VERSION
    if not can_migrate_layout(init_layout, layout_version):
        raise SystemExit(
            f"--init is layout v{init_layout} but this run is layout v{layout_version}; "
            "retrain from scratch (no --init from another layout)"
        )
    arch = obj["arch"]
    init_kind = parse_arch_kind(arch)
    want_kind = parse_arch_kind({"kind": kind} if kind else {})
    if init_kind != want_kind:
        raise SystemExit(
            f"--init is arch {init_kind} but --arch {want_kind}; do not mix architectures"
        )
    if is_set_kind(init_kind) and migrate_v2_to_v3:
        raise SystemExit(
            f"--init {init_kind} net does not migrate v2→v3; retrain from scratch (no --init)"
        )
    if arch["emb"] != emb or list(arch["hidden"]) != list(hidden):
        raise SystemExit(
            f"--init arch emb={arch['emb']} hidden={arch['hidden']} "
            f"does not match --emb {emb} --hidden {hidden}"
        )
    if len(obj["vocab"]) != vocab_n:
        raise SystemExit(
            f"--init vocab {len(obj['vocab'])} != data vocab {vocab_n}"
        )
    f_card = int(arch.get("f_card", 0))
    f_loc = int(arch.get("f_loc", 0))
    if init_kind == ARCH_SET:
        iu = int(arch.get("set_unit", SET_UNIT_DEFAULT))
        il = int(arch.get("set_loc", SET_LOC_DEFAULT))
        ih = int(arch.get("set_hand", SET_HAND_DEFAULT))
        if iu != set_unit or il != set_loc or ih != set_hand:
            raise SystemExit(
                f"--init arch set_unit={iu} set_loc={il} set_hand={ih} "
                f"does not match --set-unit {set_unit} --set-loc {set_loc} --set-hand {set_hand}"
            )
        model = SetValueNet(
            vocab_n,
            emb,
            hidden,
            layout_version=layout_version,
            f_card=f_card,
            f_loc=f_loc,
            set_unit=set_unit,
            set_loc=set_loc,
            set_hand=set_hand,
        )
    elif init_kind == ARCH_SET2:
        iu = int(arch.get("set_unit", SET_UNIT_DEFAULT))
        il = int(arch.get("set_loc", SET_LOC_DEFAULT))
        ih = int(arch.get("set_hand", SET_HAND_DEFAULT))
        ip = int(arch.get("set_pair", SET_PAIR_DEFAULT))
        if iu != set_unit or il != set_loc or ih != set_hand or ip != set_pair:
            raise SystemExit(
                f"--init arch set_unit={iu} set_loc={il} set_hand={ih} set_pair={ip} "
                f"does not match --set-unit {set_unit} --set-loc {set_loc} "
                f"--set-hand {set_hand} --set-pair {set_pair}"
            )
        model = SetValueNet2(
            vocab_n,
            emb,
            hidden,
            layout_version=layout_version,
            f_card=f_card,
            f_loc=f_loc,
            set_unit=set_unit,
            set_loc=set_loc,
            set_hand=set_hand,
            set_pair=set_pair,
        )
    else:
        model = ValueNet(vocab_n, emb, hidden, layout_version=layout_version, f_card=f_card, f_loc=f_loc)
    w = obj["weights"]
    with torch.no_grad():
        model.emb_board.weight.copy_(torch.tensor(w["emb_board"]))
        model.emb_loc.weight.copy_(torch.tensor(w["emb_loc"]))
        model.emb_hand.weight.copy_(torch.tensor(w["emb_hand"]))
        model.emb_deck.weight.copy_(torch.tensor(w["emb_deck"]))
        if model.emb_opp_deck is not None:
            if "emb_opp_deck" not in w:
                raise SystemExit("--init layout-4 net missing weights.emb_opp_deck")
            model.emb_opp_deck.weight.copy_(torch.tensor(w["emb_opp_deck"]))
        model.emb_own_gy.weight.copy_(torch.tensor(w["emb_own_gy"]))
        model.emb_opp_gy.weight.copy_(torch.tensor(w["emb_opp_gy"]))
        model.emb_leg.weight.copy_(torch.tensor(w["emb_leg"]))
        if model.W_f_card is not None and "W_f_card" in w:
            model.W_f_card.weight.copy_(torch.tensor(w["W_f_card"]))
        if model.W_f_loc is not None and "W_f_loc" in w:
            model.W_f_loc.weight.copy_(torch.tensor(w["W_f_loc"]))
        if is_set_kind(init_kind):
            _copy_linear_specs(model.phi, w["phi"])
            _copy_linear_specs(model.psi, w["psi"])
            _copy_linear_specs(model.chi, w["chi"])
            if init_kind == ARCH_SET2:
                if "rho" not in w:
                    raise SystemExit("--init set2 net missing weights.rho")
                _copy_linear_specs(model.rho, w["rho"])
            if model.omega is not None:
                if "omega" not in w:
                    raise SystemExit("--init set net missing weights.omega (v3 opp-hand encoder)")
                _copy_linear_specs(model.omega, w["omega"])
            for layer, spec in zip(model.layers, w["layers"]):
                layer.weight.copy_(torch.tensor(spec["w"]))
                layer.bias.copy_(torch.tensor(spec["b"]))
        else:
            for i, (layer, spec) in enumerate(zip(model.layers, w["layers"])):
                wt = torch.tensor(spec["w"])
                if migrate_v2_to_v3 and i == 0:
                    wt = torch.from_numpy(expand_w1_v2_to_v3(wt.numpy(), emb))
                layer.weight.copy_(wt)
                layer.bias.copy_(torch.tensor(spec["b"]))
    feat = obj.get("features") or {}
    model.card_feat_names = list(feat.get("card") or [])
    model.loc_feat_names = list(feat.get("loc") or [])
    model.residual = bool(obj.get("residual") or arch.get("residual"))
    rb = obj.get("residual_base") or arch.get("residual_base")
    if rb:
        model.residual_base = str(rb)
    elif model.residual:
        model.residual_base = EVAL_V1
    return model.to(device)


def logit_prob(p: np.ndarray | float) -> np.ndarray | float:
    """logit(clamp(p, 1e-4, 1-1e-4)). Matches engine/src/bot/net.rs."""
    p = np.clip(np.asarray(p, dtype=np.float64), 1e-4, 1.0 - 1e-4)
    out = np.log(p / (1.0 - p))
    if out.ndim == 0:
        return float(out)
    return out


def logit_prob_t(p: torch.Tensor) -> torch.Tensor:
    p = p.clamp(1e-4, 1.0 - 1e-4)
    return torch.log(p / (1.0 - p))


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
