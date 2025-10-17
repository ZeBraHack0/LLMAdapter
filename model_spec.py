# vllm/sidp/model_spec.py
# SPDX-License-Identifier: Apache-2.0
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence, Type

import importlib
import re
import torch.nn as nn


# ----------------------------
# Utilities
# ----------------------------

def import_from_string(path: str) -> Optional[Type[Any]]:
    """Import a type by 'pkg.mod:Class' or 'pkg.mod.Class'. Return None if missing."""
    if not path:
        return None
    mod_path, cls_name = None, None
    if ":" in path:
        mod_path, cls_name = path.split(":", 1)
    else:
        i = path.rfind(".")
        if i == -1:
            return None
        mod_path, cls_name = path[:i], path[i + 1 :]
    try:
        mod = importlib.import_module(mod_path)
        return getattr(mod, cls_name, None)
    except Exception:
        return None


def rgetattr(obj: Any, dotted: str) -> Any:
    """
    Recursive getattr for 'a.b.c' with support for:
      - indexing token forms: 'layers[0]'
      - dotted numeric tokens: 'layers.0' (common in named_modules paths)
    """
    cur = obj
    for token in dotted.split("."):
        # 1) pure digit token -> __getitem__ on current object
        if token.isdigit():
            idx = int(token)
            try:
                cur = cur[idx]
            except Exception as e:
                raise AttributeError(
                    f"Cannot index [{idx}] on {type(cur).__name__} while resolving {dotted!r}"
                ) from e
            continue

        # 2) normal 'name' or 'name[123]' token
        m = re.fullmatch(r"([A-Za-z_]\w*)(?:\[(\d+)\])?", token)
        if not m:
            raise AttributeError(f"Invalid attribute token: {token!r} in path {dotted!r}")

        name, idx = m.group(1), m.group(2)
        try:
            cur = getattr(cur, name)
        except Exception as e:
            raise AttributeError(
                f"Object {type(cur).__name__} has no attribute {name!r} while resolving {dotted!r}"
            ) from e

        if idx is not None:
            i = int(idx)
            try:
                cur = cur[i]
            except Exception as e:
                raise AttributeError(
                    f"Cannot index [{i}] on {type(cur).__name__} at attribute {name!r} in {dotted!r}"
                ) from e

    return cur


def build_module_name_map(root: nn.Module) -> Dict[int, str]:
    """Map id(module) -> qualified name for quick reverse lookup."""
    return {id(m): n for n, m in root.named_modules()}


def qualify_name_of(root: nn.Module, sub: nn.Module) -> Optional[str]:
    mp = build_module_name_map(root)
    return mp.get(id(sub))


def first_existing_attr(obj: Any, candidates: Sequence[str]) -> Optional[str]:
    for name in candidates:
        if hasattr(obj, name):
            return name
    return None


def try_get_attr(obj: Any, candidates: Sequence[str]) -> Optional[Any]:
    name = first_existing_attr(obj, candidates)
    return getattr(obj, name) if name else None


# ----------------------------
# Spec
# ----------------------------

@dataclass
class ModelSpec:
    """
    Generic description of a model family for SiDP parsing.

    We treat both dense MLP and MoE blocks as "ffn-like" modules that carry
    a list of param_members. Each param member is an attribute path relative
    to the ffn-like module (e.g., 'gate_up_proj.weight', 'experts.w13_weight').
    """
    name: str

    # Class hints for isinstance detection (required for strict matching).
    class_paths: List[str] = field(default_factory=list)

    # Attribute names on a "block" module to locate submodules (candidates).
    attn_attr_name: List[str] = field(default_factory=lambda: ["self_attn", "attention", "attn"])
    mlp_attr_name: List[str] = field(default_factory=lambda: ["mlp", "mixer", "ffn", "feed_forward"])
    moe_attr_name: List[str] = field(default_factory=lambda: ["block_sparse_moe", "moe", "mlp"])

    # Param members per kind ('dense'/'dense_alt'/'moe').
    param_members: Dict[str, List[str]] = field(default_factory=dict)

    # Block container hints under the top model.
    block_container_hints: List[str] = field(default_factory=list)

    # Lazily-resolved types (populated at runtime)
    _class_types: List[Type[Any]] = field(default_factory=list, init=False, repr=False)

    def resolve_classes(self) -> None:
        if self._class_types:
            return
        for p in self.class_paths:
            t = import_from_string(p)
            if isinstance(t, type):
                self._class_types.append(t)

    def matches(self, model: nn.Module) -> bool:
        """Strict: only isinstance check against declared classes."""
        self.resolve_classes()
        if not self._class_types:
            return False
        return isinstance(model, tuple(self._class_types))


# ----------------------------
# Built-in specs dictionary
# ----------------------------

MODEL_SPECS: Dict[str, ModelSpec] = {
    # LLaMA-family dense MLP
    "llama": ModelSpec(
        name="llama",
        class_paths=[
            "transformers.models.llama.modeling_llama.LlamaForCausalLM",
            "transformers.models.llama.modeling_llama.LlamaModel",
            "vllm.model_executor.models.llama.LlamaForCausalLM",
        ],
        attn_attr_name=["self_attn", "attention", "attn"],
        mlp_attr_name=["mlp", "mixer", "ffn"],
        moe_attr_name=["block_sparse_moe", "moe", "mlp"],
        param_members={
            "dense": ["gate_up_proj.weight", "down_proj.weight"],
            "dense_alt": ["gate_proj.weight", "up_proj.weight", "down_proj.weight"],
        },
        block_container_hints=["model.layers", "layers", "transformer.layers"],
    ),

    # Qwen2 / Qwen2.5 dense
    "qwen2-dense": ModelSpec(
        name="qwen2-dense",
        class_paths=[
            "transformers.models.qwen2.modeling_qwen2.Qwen2ForCausalLM",
            "transformers.models.qwen2.modeling_qwen2.Qwen2Model",
            "vllm.model_executor.models.qwen2.Qwen2ForCausalLM",
        ],
        attn_attr_name=["self_attn", "attention", "attn"],
        mlp_attr_name=["mlp", "mixer", "ffn"],
        moe_attr_name=["block_sparse_moe", "moe", "mlp"],
        param_members={
            "dense": ["gate_up_proj.weight", "down_proj.weight"],
            "dense_alt": ["gate_proj.weight", "up_proj.weight", "down_proj.weight"],
        },
        block_container_hints=["model.layers", "layers", "transformer.layers"],
    ),

    # Qwen3 fused-MoE – experts.{w13_weight, w2_weight} may live under block.mlp (e.g., mlp.experts.*)
    "qwen3-fused-moe": ModelSpec(
        name="qwen3-fused-moe",
        class_paths=[
            "vllm.model_executor.models.qwen3_moe.Qwen3MoeForCausalLM",
        ],
        attn_attr_name=["self_attn", "attention", "attn"],
        mlp_attr_name=["mlp", "mixer", "ffn"],  # MoE may still be under 'mlp'
        moe_attr_name=["block_sparse_moe", "moe", "mlp"],
        param_members={
            # Fused experts tensors: w13 packs gate+up (E, 2I, H); w2 is down (E, H, I)
            "moe": ["experts.w13_weight", "experts.w2_weight"],
        },
        block_container_hints=["model.layers", "layers", "transformer.layers"],
    ),

    # Deepseek V2 / V3 (vLLM implementation shares architecture; treat both)
    "deepseek-v3": ModelSpec(
        name="deepseek-v3",
        class_paths=[
            # vLLM Deepseek V2/V3 CausalLM classes (common placements)
            "vllm.model_executor.models.deepseek_v2.DeepseekV2ForCausalLM",
            "vllm.model_executor.models.deepseek_v2.DeepseekV3ForCausalLM",
        ],
        attn_attr_name=["self_attn", "attention", "attn"],
        mlp_attr_name=["mlp"],
        moe_attr_name=["mlp", "moe", "block_sparse_moe"],
        param_members={
            # Dense MLP in DeepseekV2MLP
            "dense": ["gate_up_proj.weight", "down_proj.weight"],
            # FusedMoE (experts live under mlp.experts; expert weights are fused)
            # Deepseek uses vLLM FusedMoE; expert tensors carry fused 'w13' (gate+up) and 'w2' (down)
            "moe": ["experts.w13_weight", "experts.w2_weight"],
        },
        block_container_hints=["model.layers", "layers"],
    ),
}


__all__ = [
    "ModelSpec",
    "MODEL_SPECS",
    "import_from_string",
    "rgetattr",
    "build_module_name_map",
    "qualify_name_of",
    "first_existing_attr",
    "try_get_attr",
]
