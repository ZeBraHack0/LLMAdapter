# vllm/sidp/parse_model.py
# SPDX-License-Identifier: Apache-2.0
from __future__ import annotations

from dataclasses import dataclass
from typing import Iterator, List, Optional, Tuple

import torch
import torch.nn as nn

from .model_spec import (
    ModelSpec,
    MODEL_SPECS,
    rgetattr,
    build_module_name_map,
    first_existing_attr,
    try_get_attr,
)


# ----------------------------
# Detection
# ----------------------------

def detect_model_spec(model: nn.Module):
    """Strict: return (name, spec) if top-level isinstance matches; else False."""
    for key in MODEL_SPECS.keys():
        spec = MODEL_SPECS[key]
        if spec.matches(model):
            print(spec)
            return key, spec
    return False


# ----------------------------
# Block enumeration
# ----------------------------

def _iter_block_containers(model: nn.Module, spec: ModelSpec) -> Iterator[Tuple[str, nn.Module]]:
    """Yield candidate block containers given hints, then fallback to scanning."""
    for path in spec.block_container_hints:
        try:
            cont = rgetattr(model, path)
            if isinstance(cont, (nn.ModuleList, list, tuple)):
                yield path, cont
            elif isinstance(cont, nn.ModuleDict):
                yield path, list(cont.values())
        except Exception:
            pass
    # Fallback: scan shallow modules to find "blocks" exposing either attr
    for name, m in model.named_modules():
        if first_existing_attr(m, spec.mlp_attr_name + spec.moe_attr_name + spec.attn_attr_name):
            if m is model:
                continue
            if first_existing_attr(m, spec.mlp_attr_name + spec.moe_attr_name):
                yield name, m


def enumerate_blocks(model: nn.Module, spec: ModelSpec) -> List[nn.Module]:
    """Return a de-duplicated, ordered list of block modules."""
    seen = set()
    blocks: List[nn.Module] = []
    for _, cont in _iter_block_containers(model, spec):
        if isinstance(cont, (list, tuple, nn.ModuleList)):
            for blk in cont:
                if isinstance(blk, nn.Module) and id(blk) not in seen:
                    seen.add(id(blk))
                    blocks.append(blk)
        elif isinstance(cont, nn.Module):
            if id(cont) not in seen:
                seen.add(id(cont))
                blocks.append(cont)
    if not blocks:
        for _, m in model.named_children():
            if first_existing_attr(m, spec.mlp_attr_name + spec.moe_attr_name):
                if id(m) not in seen:
                    seen.add(id(m))
                    blocks.append(m)
    return blocks


# ----------------------------
# MLP/MoE enumeration (dense+moe mixed)
# ----------------------------

@dataclass
class EnumeratedMLP:
    layer_index: int
    qualified_name: str
    module: nn.Module
    kind: str  # 'dense' or 'dense_alt' or 'moe'


def _has_member(mod: nn.Module, member_path: str) -> bool:
    try:
        rgetattr(mod, member_path)
        return True
    except Exception:
        return False


def _detect_kind_by_members(mod: nn.Module, spec: ModelSpec) -> Optional[str]:
    """
    Decide 'moe' / 'dense' / 'dense_alt' for a given ffn-like module by
    checking which param_members set is fully present. Prefer 'moe' first.
    This allows MoE that lives under 'mlp' (e.g., mlp.experts.*).
    """
    order = ["moe", "dense", "dense_alt"]
    for k in order:
        members = spec.param_members.get(k)
        if members and all(_has_member(mod, m) for m in members):
            return k
    return None


def enumerate_mlp_modules(model: nn.Module, spec: ModelSpec) -> List[EnumeratedMLP]:
    """
    Enumerate all FFN-like modules (dense + moe). We don't trust attribute
    names to determine kind; we *always* detect kind by param_members existence.
    """
    name_map = build_module_name_map(model)
    result: List[EnumeratedMLP] = []
    layer_idx = 0
    seen_mod_ids = set()

    blocks = enumerate_blocks(model, spec)

    for blk in blocks:
        blk_name = name_map.get(id(blk), "<unknown>")

        # candidate submodules under both mlp_attr_name and moe_attr_name
        cand_attrs = []
        a = first_existing_attr(blk, spec.mlp_attr_name)
        if a:
            cand_attrs.append(a)
        b = first_existing_attr(blk, spec.moe_attr_name)
        if b and b != a:
            cand_attrs.append(b)

        # For each candidate attribute, if it's a module, detect its kind by members
        for attr in cand_attrs:
            sub = getattr(blk, attr, None)
            if not isinstance(sub, nn.Module):
                continue
            if id(sub) in seen_mod_ids:
                continue
            kind = _detect_kind_by_members(sub, spec)
            if kind is None:
                # If this "container" does not own param members directly, try one-hop children
                for _, child in sub.named_children():
                    k2 = _detect_kind_by_members(child, spec)
                    if k2 is not None:
                        sub = child
                        kind = k2
                        break
                if kind is None:
                    continue  # not an FFN-like unit
            seen_mod_ids.add(id(sub))
            qn = f"{blk_name}.{attr}"
            # If we picked a nested child as the real module, refine qn
            if sub is not getattr(blk, attr, None):
                # try to find exact child name under attr
                sub_map = {id(m): n for n, m in getattr(blk, attr).named_modules()}
                tail = sub_map.get(id(sub))
                if tail:
                    qn = f"{blk_name}.{attr}.{tail}"
            result.append(EnumeratedMLP(layer_idx, qn, sub, kind))
            layer_idx += 1

    # Final fallback: wide scan any module that matches members directly
    if not result:
        for name, m in model.named_modules():
            k = _detect_kind_by_members(m, spec)
            if k:
                result.append(EnumeratedMLP(layer_idx, name, m, k))
                layer_idx += 1

    return result


# ----------------------------
# Resolve block & attention from MLP-qualified name
# ----------------------------

def resolve_block_and_attn_from_mlp_name(model: nn.Module, spec: ModelSpec,
                                         mlp_qualified_name: str) -> Tuple[nn.Module, nn.Module]:
    """Given '...blockX.mlp' or '...blockX.mlp.experts', return (block, attn)."""
    # Strip last component(s) until we find a block that has attn sibling
    parts = mlp_qualified_name.split(".")
    for cut in range(len(parts) - 1, 0, -1):
        parent_path = ".".join(parts[:cut])
        block = rgetattr(model, parent_path)
        if not isinstance(block, nn.Module):
            continue
        attn = try_get_attr(block, spec.attn_attr_name)
        if isinstance(attn, nn.Module):
            return block, attn
    raise RuntimeError(f"Cannot locate block/attention for {mlp_qualified_name}")


# ----------------------------
# Param tensor access
# ----------------------------

def get_mlp_param_tensors(mlp_module: nn.Module, spec: ModelSpec,
                          kind_hint: Optional[str] = None) -> List[torch.Tensor]:
    """
    Return the list of parameter tensors for this FFN-like module.
    If kind_hint is None, auto-detect by presence of members (prefer 'moe').
    """
    kinds: List[str] = []
    if kind_hint:
        kinds = [kind_hint]
    else:
        for k in ("moe", "dense", "dense_alt"):
            if k in spec.param_members:
                kinds.append(k)

    last_error: Optional[Exception] = None
    for k in kinds:
        members = spec.param_members.get(k)
        if not members:
            continue
        try:
            tensors = [rgetattr(mlp_module, path) for path in members]
            if all(isinstance(t, torch.Tensor) for t in tensors):
                return tensors
        except Exception as e:
            last_error = e
    raise RuntimeError(
        f"Cannot resolve param tensors on {type(mlp_module).__name__}. "
        f"Tried kinds={kinds}, spec.members keys={list(spec.param_members.keys())}"
    ) from last_error


# ----------------------------
# CAS helpers: hidden size & dtype
# ----------------------------

@dataclass
class HiddenInfo:
    hidden_size: int
    dtype: torch.dtype


def infer_hidden_info(mlp_module: nn.Module, spec: ModelSpec,
                      kind_hint: Optional[str] = None) -> HiddenInfo:
    """
    Infer hidden dimension H and dtype for CAS fusion buffers.

    Heuristics:
    - Dense (fused gate_up + down):
        * 'down_proj.weight' -> (H, I) ⇒ H = shape[0]
        * 'gate_up_proj.weight' -> (2I, H) ⇒ H = shape[1]
        * alt split: use 'down_proj.weight'[0]
    - MoE fused (experts.w13_weight, experts.w2_weight):
        * w13_weight: (E, 2I, H) ⇒ H = shape[-1]
        * w2_weight:  (E, H, I)   ⇒ H = shape[1]
    """
    # Attempt param-based inference first
    probes: List[Tuple[str, int]] = []
    if kind_hint == "moe":
        probes.extend([("experts.w13_weight", -1), ("experts.w2_weight", 1)])
    else:
        probes.extend([("down_proj.weight", 0), ("gate_up_proj.weight", 1),
                       ("gate_proj.weight", 1), ("up_proj.weight", 1)])

    for member, dim_idx in probes:
        try:
            t = rgetattr(mlp_module, member)
            if isinstance(t, torch.Tensor) and t.ndim >= abs(dim_idx):
                H = t.shape[dim_idx]
                return HiddenInfo(int(H), t.dtype)
        except Exception:
            pass

    # Fallback: find a Linear with out_features; use the largest out_features as H
    H = None
    dtype = None
    for m in mlp_module.modules():
        if isinstance(m, nn.Linear):
            w = m.weight
            if isinstance(w, torch.Tensor):
                h = w.shape[0]
                if H is None or h > H:
                    H = int(h)
                    dtype = w.dtype
    if H is not None and dtype is not None:
        return HiddenInfo(H, dtype)

    raise RuntimeError(f"Cannot infer hidden size for module {type(mlp_module).__name__}")


__all__ = [
    "ModelSpec",
    "MODEL_SPECS",
    "detect_model_spec",
    "enumerate_mlp_modules",
    "resolve_block_and_attn_from_mlp_name",
    "get_mlp_param_tensors",
    "infer_hidden_info",
    "EnumeratedMLP",
]
