"""Policy-net architecture shared by train_policy.py. Must match engine/src/bot/pnet.rs.

State encoding reuses ``value_arch.ValueNet.concat_x`` (embeddings with static
card features folded in). Play encoding is 2 vocab ids + 22 dense fields.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from value_arch import (
    FORMAT_VERSION,
    LAYOUT_VERSION,
    ValueNet,
    in_dim,
    layout_dict,
)

POLICY_IDS_LEN = 2
POLICY_DENSE_LEN = 22
POLICY_IN_LEGAL = 21
KIND = "policy"


class PolicyNet(nn.Module):
    """State trunk → h_s, play tower → h_p, head on [h_s, h_p, h_s*h_p] → logit.

    The state encoder is a ``ValueNet`` used only for ``concat_x`` / embeddings /
    ``W_f``. Its MLP layers are unused and frozen.
    """

    def __init__(
        self,
        vocab_n: int,
        emb: int = 8,
        trunk: list[int] | None = None,
        play_h: int = 64,
        head_h: int = 64,
        layout_version: int = LAYOUT_VERSION,
        f_card: int = 0,
        f_loc: int = 0,
    ):
        super().__init__()
        trunk = list(trunk or [128, 64])
        if not trunk:
            raise ValueError("trunk must be non-empty")
        if play_h != trunk[-1]:
            raise ValueError(f"play hidden {play_h} must equal trunk[-1] {trunk[-1]} (h_s * h_p)")
        self.vocab_n = vocab_n
        self.emb = emb
        self.trunk_sizes = list(trunk)
        self.play_h = int(play_h)
        self.head_h = int(head_h)
        self.layout_version = int(layout_version)
        self.f_card = int(f_card)
        self.f_loc = int(f_loc)
        self.encoder = ValueNet(
            vocab_n,
            emb,
            list(trunk),
            layout_version=layout_version,
            f_card=f_card,
            f_loc=f_loc,
        )
        for p in self.encoder.layers.parameters():
            p.requires_grad = False
        inn = in_dim(emb, self.layout_version)
        dims = [inn] + list(trunk)
        self.trunk = nn.ModuleList(nn.Linear(a, b) for a, b in zip(dims, dims[1:]))
        self.emb_play = nn.Embedding(vocab_n, emb)
        play_in = 2 * emb + POLICY_DENSE_LEN
        self.play = nn.Linear(play_in, play_h)
        hs = trunk[-1]
        self.head = nn.ModuleList(
            [
                nn.Linear(3 * hs, head_h),
                nn.Linear(head_h, 1),
            ]
        )

    def set_feature_tables(
        self,
        card: np.ndarray | None,
        loc: np.ndarray | None,
        card_names: list[str] | None = None,
        loc_names: list[str] | None = None,
    ) -> None:
        self.encoder.set_feature_tables(card, loc, card_names, loc_names)

    def concat_x(self, dense: torch.Tensor, ids: torch.Tensor, id_dropout: float = 0.0) -> torch.Tensor:
        return self.encoder.concat_x(dense, ids, id_dropout=id_dropout)

    def state_h(self, dense: torch.Tensor, ids: torch.Tensor, id_dropout: float = 0.0) -> torch.Tensor:
        x = self.concat_x(dense, ids, id_dropout=id_dropout)
        for layer in self.trunk:
            x = F.relu(layer(x))
        return x

    def _play_embed(self, play_ids: torch.Tensor) -> torch.Tensor:
        orig = play_ids.long()
        v = self.vocab_n
        orig = torch.where((orig < 0) | (orig >= v), torch.ones_like(orig), orig)
        e = self.emb_play(orig)
        wf = self.encoder.W_f_card
        if wf is not None and self.f_card > 0:
            table = self.encoder.card_feat_table
            idx = orig
            valid = (idx > 0) & (idx < table.shape[0])
            idx0 = torch.where(valid, idx, torch.zeros_like(idx))
            feat = table[idx0] * valid.unsqueeze(-1).to(e.dtype)
            e = e + wf(feat)
        return e

    def forward(
        self,
        dense: torch.Tensor,
        ids: torch.Tensor,
        play_ids: torch.Tensor,
        play_dense: torch.Tensor,
        id_dropout: float = 0.0,
        decision_idx: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Logits for each play.

        ``dense``/``ids`` are either one state per play (``decision_idx is None``,
        the pnetcheck / per-row path) or one state per decision, in which case
        ``decision_idx`` (int64 [n_plays]) gathers ``h_s`` onto each play. The
        two paths are the same math; the second runs the trunk once per decision.
        """
        h_s = self.state_h(dense, ids, id_dropout=id_dropout)
        if decision_idx is not None:
            h_s = h_s.index_select(0, decision_idx.long())
        pe = self._play_embed(play_ids)
        acting = pe[:, 0, :]
        target = pe[:, 1, :]
        p = torch.cat([acting, target, play_dense.float()], dim=1)
        h_p = F.relu(self.play(p))
        h = torch.cat([h_s, h_p, h_s * h_p], dim=1)
        h = F.relu(self.head[0](h))
        return self.head[1](h).squeeze(-1)


def export_policy_json(model: PolicyNet, vocab: list[str], meta: dict, path: Path) -> None:
    enc = model.encoder
    weights = {
        "emb_board": enc.emb_board.weight.detach().cpu().tolist(),
        "emb_loc": enc.emb_loc.weight.detach().cpu().tolist(),
        "emb_hand": enc.emb_hand.weight.detach().cpu().tolist(),
        "emb_deck": enc.emb_deck.weight.detach().cpu().tolist(),
        "emb_own_gy": enc.emb_own_gy.weight.detach().cpu().tolist(),
        "emb_opp_gy": enc.emb_opp_gy.weight.detach().cpu().tolist(),
        "emb_leg": enc.emb_leg.weight.detach().cpu().tolist(),
        "emb_play": model.emb_play.weight.detach().cpu().tolist(),
        "trunk": [
            {"w": layer.weight.detach().cpu().tolist(), "b": layer.bias.detach().cpu().tolist()}
            for layer in model.trunk
        ],
        "play": [
            {"w": model.play.weight.detach().cpu().tolist(), "b": model.play.bias.detach().cpu().tolist()}
        ],
        "head": [
            {"w": layer.weight.detach().cpu().tolist(), "b": layer.bias.detach().cpu().tolist()}
            for layer in model.head
        ],
    }
    if enc.W_f_card is not None:
        weights["W_f_card"] = enc.W_f_card.weight.detach().cpu().tolist()
    if enc.W_f_loc is not None:
        weights["W_f_loc"] = enc.W_f_loc.weight.detach().cpu().tolist()
    arch = {
        "emb": model.emb,
        "trunk": model.trunk_sizes,
        "play": model.play_h,
        "head": model.head_h,
    }
    if model.f_card:
        arch["f_card"] = model.f_card
    if model.f_loc:
        arch["f_loc"] = model.f_loc
    obj = {
        "kind": KIND,
        "format_version": FORMAT_VERSION,
        "encoding": layout_dict(model.layout_version),
        "vocab": vocab,
        "arch": arch,
        "weights": weights,
        "meta": meta,
    }
    if enc.card_feat_names or enc.loc_feat_names:
        obj["features"] = {"card": enc.card_feat_names, "loc": enc.loc_feat_names}
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj), encoding="utf-8")


def load_policy_init(
    path: Path,
    vocab_n: int,
    emb: int,
    trunk: list[int],
    play_h: int,
    head_h: int,
    device: torch.device,
    layout_version: int,
) -> PolicyNet:
    obj = json.loads(path.read_text(encoding="utf-8"))
    if obj.get("kind") != KIND:
        raise SystemExit(f"--init {path} is not a policy net (kind={obj.get('kind')!r})")
    init_layout = int(obj.get("encoding", {}).get("layout_version", 1))
    if init_layout != layout_version:
        raise SystemExit(
            f"--init is layout v{init_layout} but the shards are layout v{layout_version}; "
            "retrain from scratch when switching layout (no --init)"
        )
    arch = obj["arch"]
    if (
        arch["emb"] != emb
        or list(arch["trunk"]) != list(trunk)
        or int(arch["play"]) != play_h
        or int(arch["head"]) != head_h
    ):
        raise SystemExit(
            f"--init arch emb={arch['emb']} trunk={arch['trunk']} play={arch['play']} "
            f"head={arch['head']} does not match --emb {emb} --trunk {trunk} "
            f"--play {play_h} --head {head_h}"
        )
    if len(obj["vocab"]) != vocab_n:
        raise SystemExit(f"--init vocab {len(obj['vocab'])} != data vocab {vocab_n}")
    f_card = int(arch.get("f_card", 0))
    f_loc = int(arch.get("f_loc", 0))
    model = PolicyNet(
        vocab_n,
        emb,
        trunk,
        play_h,
        head_h,
        layout_version=layout_version,
        f_card=f_card,
        f_loc=f_loc,
    )
    w = obj["weights"]
    enc = model.encoder
    with torch.no_grad():
        enc.emb_board.weight.copy_(torch.tensor(w["emb_board"]))
        enc.emb_loc.weight.copy_(torch.tensor(w["emb_loc"]))
        enc.emb_hand.weight.copy_(torch.tensor(w["emb_hand"]))
        enc.emb_deck.weight.copy_(torch.tensor(w["emb_deck"]))
        enc.emb_own_gy.weight.copy_(torch.tensor(w["emb_own_gy"]))
        enc.emb_opp_gy.weight.copy_(torch.tensor(w["emb_opp_gy"]))
        enc.emb_leg.weight.copy_(torch.tensor(w["emb_leg"]))
        model.emb_play.weight.copy_(torch.tensor(w["emb_play"]))
        if enc.W_f_card is not None and "W_f_card" in w:
            enc.W_f_card.weight.copy_(torch.tensor(w["W_f_card"]))
        if enc.W_f_loc is not None and "W_f_loc" in w:
            enc.W_f_loc.weight.copy_(torch.tensor(w["W_f_loc"]))
        for layer, spec in zip(model.trunk, w["trunk"]):
            layer.weight.copy_(torch.tensor(spec["w"]))
            layer.bias.copy_(torch.tensor(spec["b"]))
        model.play.weight.copy_(torch.tensor(w["play"][0]["w"]))
        model.play.bias.copy_(torch.tensor(w["play"][0]["b"]))
        for layer, spec in zip(model.head, w["head"]):
            layer.weight.copy_(torch.tensor(spec["w"]))
            layer.bias.copy_(torch.tensor(spec["b"]))
    feat = obj.get("features") or {}
    enc.card_feat_names = list(feat.get("card") or [])
    enc.loc_feat_names = list(feat.get("loc") or [])
    return model.to(device)


def decision_softmax_ce(
    logits: torch.Tensor,
    targets: torch.Tensor,
    decision_idx: torch.Tensor,
) -> torch.Tensor:
    """Per-decision softmax cross-entropy via ``index_add`` / scatter.

    ``targets`` are raw mix masses; they are normalised within each decision.
    Decisions whose target sum is 0 are skipped. Mean is over remaining decisions.
    """
    if logits.numel() == 0:
        return logits.new_zeros(())
    n_dec = int(decision_idx.max().item()) + 1
    max_l = logits.new_full((n_dec,), float("-inf"))
    max_l.scatter_reduce_(0, decision_idx, logits, reduce="amax", include_self=True)
    exp = (logits - max_l[decision_idx]).exp()
    z = logits.new_zeros(n_dec)
    z = z.index_add(0, decision_idx, exp)
    log_p = logits - max_l[decision_idx] - z.clamp_min(1e-12).log()[decision_idx]
    tsum = logits.new_zeros(n_dec)
    tsum = tsum.index_add(0, decision_idx, targets)
    good = tsum > 0
    t_norm = targets / tsum[decision_idx].clamp_min(1e-12)
    row = -t_norm * log_p
    dec_loss = logits.new_zeros(n_dec)
    dec_loss = dec_loss.index_add(0, decision_idx, row)
    if not good.any():
        return logits.new_zeros(())
    return dec_loss[good].mean()


def recall_at_k(
    scores: np.ndarray,
    targets: np.ndarray,
    decision: np.ndarray,
    k: int,
) -> float:
    """Share of target mass covered by the top-K ranked plays, averaged per decision.

    Ties keep original row order (stable sort). Decisions with target sum 0 are skipped.
    """
    scores = np.asarray(scores)
    targets = np.asarray(targets, dtype=np.float64)
    decision = np.asarray(decision)
    recs: list[float] = []
    order = np.argsort(decision, kind="mergesort")
    i = 0
    n = len(order)
    while i < n:
        d = decision[order[i]]
        j = i
        while j < n and decision[order[j]] == d:
            j += 1
        idx = order[i:j]
        t = targets[idx]
        tsum = float(t.sum())
        if tsum > 0:
            s = scores[idx]
            # higher score first; ties by original row order inside the decision
            # (idx is already in row order because mergesort on decision is stable
            # and rows of a decision are contiguous in file order — but they may
            # not be if we sliced; use the original positions).
            pos = np.arange(len(idx))
            # sort by (-score, original position)
            key = np.lexsort((pos, -s))
            take = key[: min(k, len(key))]
            recs.append(float(t[take].sum() / tsum))
        i = j
    if not recs:
        return float("nan")
    return float(np.mean(recs))
