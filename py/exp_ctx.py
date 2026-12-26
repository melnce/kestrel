#!/usr/bin/env python3
"""EXPERIMENT (not for merge): train_value.py with cheap card/location interactions in the set net.

Like exp_attn.py, but with a design the engine could run at about the price of the present net:
every location block also sees both hands and the globals, and a second location layer sees the
other two locations. Flags: exactly those of `train_value.py --arch set --full-view ...`, plus
--ctx-dim and --mix-dim. Writes <out>.pt and <out>.meta.json, no Rust export, no parity check.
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
_p.add_argument("--ctx-dim", type=int, default=64, help="width of the shared context vector")
_p.add_argument("--mix-dim", type=int, default=64, help="width of the second location layer")
OPT, _rest = _p.parse_known_args()

N_LOC = va.N_LOC


class CtxValueNet(va.SetValueNet):
    def __init__(self, vocab_n, emb, hidden, **kw):
        super().__init__(vocab_n, emb, hidden, **kw)
        if self.layout_version != va.LAYOUT_VERSION_V4:
            raise SystemExit("exp_ctx needs --full-view (layout 4)")
        L, c, m = self.set_loc, OPT.ctx_dim, OPT.mix_dim
        base = va.set_trunk_in_dim(emb, self.set_loc, self.set_hand, self.layout_version)
        self.n_rest = base - N_LOC * L  # hand pools, bags, globals
        self.ctx = nn.Linear(self.n_rest, c)
        # [this location, sum of the other two, max of the other two, context] -> mix -> mix
        self.mix1 = nn.Linear(3 * L + c, m)
        self.mix2 = nn.Linear(m, m)
        dims = [base + N_LOC * m, *self.hidden, 1]
        self.layers = nn.ModuleList(nn.Linear(a, b) for a, b in zip(dims, dims[1:]))

    def forward(self, dense, ids, id_dropout: float = 0.0):
        x, _ = self._set_parts(dense, ids, id_dropout=id_dropout)
        L = self.set_loc
        loc = x[:, : N_LOC * L].reshape(-1, N_LOC, L)
        c = F.relu(self.ctx(x[:, N_LOC * L :])).unsqueeze(1).expand(-1, N_LOC, -1)
        others = [torch.stack([loc[:, j] for j in range(N_LOC) if j != i], 1) for i in range(N_LOC)]
        o_sum = torch.stack([o.sum(1) for o in others], 1)
        o_max = torch.stack([o.amax(1) for o in others], 1)
        h = F.relu(self.mix1(torch.cat([loc, o_sum, o_max, c], 2)))
        h = F.relu(self.mix2(h))
        x = torch.cat([x, h.flatten(1)], 1)
        for k, layer in enumerate(self.layers):
            x = layer(x)
            if k + 1 < len(self.layers):
                x = F.relu(x)
        return x.squeeze(-1)


def make_model(vocab_n, emb, hidden, layout, f_card, f_loc, arch, set_unit, set_loc, set_hand, set_pair=0):
    if arch != va.ARCH_SET:
        raise SystemExit("exp_ctx needs --arch set")
    print(f"exp_ctx ctx={OPT.ctx_dim} mix={OPT.mix_dim}")
    return CtxValueNet(
        vocab_n, emb, hidden, layout_version=layout, f_card=f_card, f_loc=f_loc,
        set_unit=set_unit, set_loc=set_loc, set_hand=set_hand,
    )


def export_checkpoint(model, vocab, meta, out):
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    meta = dict(meta, ctx=vars(OPT))
    torch.save({"state": model.state_dict(), "vocab": vocab, "meta": meta}, out.with_suffix(".pt"))
    out.with_suffix(".meta.json").write_text(json.dumps(meta))


tv.make_model = make_model
tv.export_json = export_checkpoint
tv.parity_check = lambda *a, **k: print("exp_ctx: no export, parity check skipped")

if __name__ == "__main__":
    if "--init" in _rest:
        raise SystemExit("exp_ctx trains from scratch only")
    sys.argv = [sys.argv[0], *_rest]
    tv.main()
