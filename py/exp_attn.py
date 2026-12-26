#!/usr/bin/env python3
"""EXPERIMENT (not for merge): train_value.py with an attention block next to the set encoders.

Same data, losses, splits and printed scores as train_value.py. Usage: the exact flags of a
`train_value.py --arch set --full-view ...` run, plus the --attn-* options below. Writes a torch
checkpoint (<out>.pt) and a small json with the scores; there is no Rust export and no parity check,
because the engine cannot run this net. It only answers whether a richer net fits the labels better.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import torch
import torch.nn as nn
import torch.nn.functional as F

import train_value as tv
import value_arch as va

_p = argparse.ArgumentParser(add_help=False, allow_abbrev=False)
_p.add_argument("--attn-dim", type=int, default=64)
_p.add_argument("--attn-layers", type=int, default=2)
_p.add_argument("--attn-heads", type=int, default=4)
OPT, _rest = _p.parse_known_args()

N_SLOT, N_LOC, N_HAND = va.N_BOARD, va.N_LOC, va.N_HAND


class AttnValueNet(va.SetValueNet):
    """SetValueNet trunk input + [CLS and location tokens] of a small transformer over all slots."""

    def __init__(self, vocab_n, emb, hidden, **kw):
        super().__init__(vocab_n, emb, hidden, **kw)
        if self.layout_version != va.LAYOUT_VERSION_V4:
            raise SystemExit("exp_attn needs --full-view (layout 4)")
        d = OPT.attn_dim
        self.t_unit = nn.Linear(emb + va.SLOT_DENSE, d)
        self.t_loc = nn.Linear(emb + va.LOC_DENSE, d)
        self.t_hand = nn.Linear(emb + va.HAND_DENSE, d)
        n_side = va.GLOBAL_DENSE_V4 + va.N_BAGS_V4 * emb
        self.t_cls = nn.Linear(n_side, d)
        # type: own unit, opp unit, location, own hand, opp hand, cls; place: 3 locations + "none"
        self.type_emb = nn.Embedding(6, d)
        self.place_emb = nn.Embedding(N_LOC + 1, d)
        layer = nn.TransformerEncoderLayer(
            d, OPT.attn_heads, 2 * d, dropout=0.0, batch_first=True, norm_first=True
        )
        self.enc = nn.TransformerEncoder(layer, OPT.attn_layers, enable_nested_tensor=False)
        self.enc_norm = nn.LayerNorm(d)
        half = N_SLOT // 2
        types = [0] * half + [1] * half + [2] * N_LOC + [3] * N_HAND + [4] * N_HAND + [5]
        unit_place = [s // va.SPACES_PER_LOC for s in range(half)]
        places = unit_place + unit_place + list(range(N_LOC)) + [N_LOC] * (2 * N_HAND + 1)
        self.register_buffer("tok_type", torch.tensor(types), persistent=False)
        self.register_buffer("tok_place", torch.tensor(places), persistent=False)
        base = va.set_trunk_in_dim(emb, self.set_loc, self.set_hand, self.layout_version)
        dims = [base + d * (1 + N_LOC), *self.hidden, 1]
        self.layers = nn.ModuleList(nn.Linear(a, b) for a, b in zip(dims, dims[1:]))
        self.n_side = n_side

    def forward(self, dense, ids, id_dropout: float = 0.0):
        # One dropout draw for both branches: drop here, then run the set part without dropout.
        orig = va._map_ids(ids, self.vocab_n)
        dropped = va._map_ids(va._apply_id_dropout(orig, id_dropout, self.training), self.vocab_n)
        x, _ = self._set_parts_from(dense, orig, dropped)
        dense = dense.float()
        use_card = self.W_f_card is not None and self.f_card > 0
        use_loc = self.W_f_loc is not None and self.f_loc > 0
        b = dense.size(0)

        def cards(table, start, n):
            o, dr = orig[:, start : start + n], dropped[:, start : start + n]
            e = table(dr)
            if use_card:
                feat = va._feat_rows(self.card_feat_table, o.reshape(-1))
                e = e + self.W_f_card(feat).reshape(b, n, -1)
            return e

        i = 0
        ud = dense[:, i : i + N_SLOT * va.SLOT_DENSE].reshape(b, N_SLOT, va.SLOT_DENSE)
        i += N_SLOT * va.SLOT_DENSE
        ld = dense[:, i : i + N_LOC * va.LOC_DENSE].reshape(b, N_LOC, va.LOC_DENSE)
        i += N_LOC * va.LOC_DENSE
        hd = dense[:, i : i + 2 * N_HAND * va.HAND_DENSE].reshape(b, 2 * N_HAND, va.HAND_DENSE)
        le = self.emb_loc(dropped[:, va.ID_LOC : va.ID_LOC + N_LOC])
        if use_loc:
            feat = va._feat_rows(self.loc_feat_table, orig[:, va.ID_LOC : va.ID_LOC + N_LOC].reshape(-1))
            le = le + self.W_f_loc(feat).reshape(b, N_LOC, -1)
        ue = cards(self.emb_board, va.ID_BOARD, N_SLOT)
        he = cards(self.emb_hand, va.ID_HAND, 2 * N_HAND)
        tok = torch.cat(
            [
                self.t_unit(torch.cat([ue, ud], 2)),
                self.t_loc(torch.cat([le, ld], 2)),
                self.t_hand(torch.cat([he, hd], 2)),
                self.t_cls(x[:, -self.n_side :]).unsqueeze(1),
            ],
            dim=1,
        )
        tok = tok + self.type_emb(self.tok_type) + self.place_emb(self.tok_place)
        never = torch.zeros(b, N_LOC, dtype=torch.bool, device=dense.device)
        pad = torch.cat(
            [
                orig[:, va.ID_BOARD : va.ID_BOARD + N_SLOT] == 0,
                never,
                orig[:, va.ID_HAND : va.ID_HAND + 2 * N_HAND] == 0,
                never[:, :1],
            ],
            dim=1,
        )
        h = self.enc_norm(self.enc(tok, src_key_padding_mask=pad))
        x = torch.cat([x, h[:, -1], h[:, N_SLOT : N_SLOT + N_LOC].reshape(b, -1)], dim=1)
        for k, layer in enumerate(self.layers):
            x = layer(x)
            if k + 1 < len(self.layers):
                x = F.relu(x)
        return x.squeeze(-1)

    def _set_parts_from(self, dense, orig, dropped):
        """`_set_parts` with a given dropout draw (features keep the undropped ids, as there)."""
        real = va._apply_id_dropout
        va._apply_id_dropout = lambda o, p, t: dropped
        try:
            return self._set_parts(dense, orig, id_dropout=0.0)
        finally:
            va._apply_id_dropout = real


def make_model(vocab_n, emb, hidden, layout, f_card, f_loc, arch, set_unit, set_loc, set_hand, set_pair=0):
    if arch != va.ARCH_SET:
        raise SystemExit("exp_attn needs --arch set")
    print(f"exp_attn dim={OPT.attn_dim} layers={OPT.attn_layers} heads={OPT.attn_heads}")
    return AttnValueNet(
        vocab_n, emb, hidden, layout_version=layout, f_card=f_card, f_loc=f_loc,
        set_unit=set_unit, set_loc=set_loc, set_hand=set_hand,
    )


def export_checkpoint(model, vocab, meta, out):
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    meta = dict(meta, attn=vars(OPT))
    torch.save({"state": model.state_dict(), "vocab": vocab, "meta": meta}, out.with_suffix(".pt"))
    out.with_suffix(".meta.json").write_text(json.dumps(meta))


tv.make_model = make_model
tv.export_json = export_checkpoint
tv.parity_check = lambda *a, **k: print("exp_attn: no export, parity check skipped")

if __name__ == "__main__":
    if "--init" in _rest:
        raise SystemExit("exp_attn trains from scratch only")
    sys.argv = [sys.argv[0], *_rest]
    tv.main()
