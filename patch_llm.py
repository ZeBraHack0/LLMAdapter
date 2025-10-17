# SPDX-License-Identifier: Apache-2.0
from __future__ import annotations

import time
from typing import Dict, List, Tuple

import torch


from .parse_model import (
    detect_model_spec,
    enumerate_mlp_modules,          
    resolve_block_and_attn_from_mlp_name,
    get_mlp_param_tensors,
    infer_hidden_info,              
)



_ORIG_FWD_ATT = None


def install_my_for_llm(model: torch.nn.Module) -> None:
    # ---- detect model family & enumerate FFN-like modules ----
    _name, spec = detect_model_spec(model)
    mlps = enumerate_mlp_modules(model, spec)  # List[EnumeratedMLP]
    if not mlps:
        return

    
    info = infer_hidden_info(mlps[0].module, spec, kind_hint=mlps[0].kind)

    # 1) Read per-layer members/meta
    for m in mlps:
        li = m.layer_index
        members = spec.param_members.get(m.kind) or spec.param_members.get("dense")
        assert members, f"No param_members for kind={m.kind} in spec {spec.name}"
        tensors = get_mlp_param_tensors(m.module, spec, kind_hint=m.kind)

    # 2) distinguish between class-level binding and instance-level binding
    def _my_attn_forward(self,
                           positions: torch.Tensor,
                           hidden_states: torch.Tensor,
                           *args, **kwargs):
        li = getattr(self, "_my_layer_index", -1)

        return _ORIG_FWD_ATT(self, positions, hidden_states, *args, **kwargs)


    def make_mlp_forward_wrapper(mlp_mod, _ORIG_FWD_MLP):
        def _my_mlp_forward(self: torch.nn.Module, x, *args, **kwargs):
            li = getattr(self, "_my_layer_index", -1)

            out = _ORIG_FWD_MLP(x, *args, **kwargs)

            return out

        return _my_mlp_forward.__get__(mlp_mod, mlp_mod.__class__)

    # ---- Patch forwards ----
    global _ORIG_FWD_ATT
    _ORIG_FWD_ATT = None

    # We attach wrappers to *resolved* block-local attention & MLP modules
    for m in mlps:
        li = m.layer_index
        mlp = m.module
        _ORIG_FWD_MLP = mlp.forward
        setattr(mlp, "_my_layer_index", li)
        mlp.forward = make_mlp_forward_wrapper(mlp, _ORIG_FWD_MLP)

        # Resolve attention sibling and patch its forward for inflight topping
        block, attn = resolve_block_and_attn_from_mlp_name(model, spec, m.qualified_name)
        if _ORIG_FWD_ATT is None:
            _ORIG_FWD_ATT = type(attn).forward
        setattr(attn, "_my_layer_index", li)
        attn.forward = _my_attn_forward.__get__(attn, attn.__class__)