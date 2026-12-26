"""Conservative static block-head detector for single-slot DP-SGD hook engines."""

from __future__ import annotations

from collections import defaultdict
from typing import Any, Callable, Dict, Iterable, List, Optional, Tuple, Type

import torch
import torch.nn as nn


def _supported_layer_types(
    supported_types: Optional[Iterable[Type[nn.Module]]] = None,
) -> Tuple[Type[nn.Module], ...]:
    if supported_types is not None:
        return tuple(supported_types)
    try:
        from fastDP.supported_layers_grad_samplers import (
            _supported_layers_norm_sample_AND_clipping,
        )
        return tuple(_supported_layers_norm_sample_AND_clipping)
    except Exception:
        return (nn.Linear, nn.Embedding, nn.LayerNorm, nn.Conv1d, nn.Conv2d)


def predict_fastdp_outcome(
    model: nn.Module,
    sample_batch: Dict[str, torch.Tensor],
    clipping_style: str,
    clipping_fn: str,
    forward_fn: Optional[Callable[[nn.Module, Dict[str, torch.Tensor]], torch.Tensor]] = None,
    supported_types: Optional[Iterable[Type[nn.Module]]] = None,
) -> Dict[str, Any]:
    """Predict fastDP 2.0.0 behavior from block-head operational semantics.

    Runs one standard forward/backward trace with lightweight trace hooks
    (zero DP clipping hooks) to collect:
      1. Supported trainable modules and block-head set ``H`` (by registration order),
      2. Per-module forward invocation counts ``R(m)``,
      3. Per-parameter sharing multiplicity ``K(p)`` across distinct modules,
      4. Backward hook firing order.

    Returns a dictionary containing:
      - ``predicted_class`` in ``{"EXACT", "CRASH", "SILENT_CORRUPT_ONLY", "SILENT_BREACH"}``
      - ``predicted_carryover`` (bool)
      - structural trace diagnostics.
    """
    types_tuple = _supported_layer_types(supported_types)

    def _is_supported_trainable(mod: nn.Module) -> bool:
        if type(mod) not in types_tuple:
            return False
        w_req = (
            hasattr(mod, "weight")
            and isinstance(mod.weight, nn.Parameter)
            and mod.weight.requires_grad
        )
        b_req = (
            hasattr(mod, "bias")
            and isinstance(mod.bias, nn.Parameter)
            and mod.bias.requires_grad
        )
        return bool(w_req or b_req)

    named_layers: List[Tuple[str, nn.Module]] = [
        (n, m) for n, m in model.named_modules() if _is_supported_trainable(m)
    ]
    layer_names = [n for n, _ in named_layers]
    layer_map = dict(named_layers)

    if not named_layers:
        return {
            "predicted_class": "EXACT",
            "predicted_carryover": False,
            "reason": "no_supported_layers",
        }

    if clipping_style in ("layer-wise", "param-wise"):
        block_heads = set(layer_names)
    else:
        block_heads = {layer_names[0]}

    param_to_modules: Dict[int, List[str]] = defaultdict(list)
    for n, m in named_layers:
        for p in m.parameters(recurse=False):
            if p.requires_grad:
                param_to_modules[p.data_ptr()].append(n)
    tied_modules = {
        m_name for mods in param_to_modules.values() if len(mods) > 1 for m_name in mods
    }

    fwd_counts: Dict[str, int] = defaultdict(int)
    bwd_seq: List[str] = []
    handles = []

    for n, m in named_layers:
        def _mk_fwd(name: str):
            def _h(_mod, _inp, _out):
                fwd_counts[name] += 1
            return _h

        def _mk_bwd(name: str):
            def _h(_mod, _gin, _gout):
                bwd_seq.append(name)
            return _h

        handles.append(m.register_forward_hook(_mk_fwd(n)))
        handles.append(m.register_backward_hook(_mk_bwd(n)))

    try:
        model.zero_grad(set_to_none=True)
        loss = forward_fn(model, sample_batch) if forward_fn is not None else model(**sample_batch).loss
        loss.backward()
        model.zero_grad(set_to_none=True)
    finally:
        for h in handles:
            h.remove()

    has_act: Dict[str, bool] = {
        n: (
            fwd_counts[n] > 0
            and hasattr(layer_map[n], "weight")
            and layer_map[n].weight is not None
            and layer_map[n].weight.requires_grad
        )
        for n in layer_names
    }
    has_bias_grad: Dict[str, bool] = {n: False for n in layer_names}
    param_has_norm: Dict[int, bool] = defaultdict(bool)
    param_priv_accum_count: Dict[int, int] = defaultdict(int)
    param_had_overwrite: Dict[int, bool] = defaultdict(bool)
    param_seen_bwd: Dict[int, int] = defaultdict(int)

    crashed = False
    crash_reason = None

    for mod_name in bwd_seq:
        mod = layer_map[mod_name]
        w = getattr(mod, "weight", None)
        b = getattr(mod, "bias", None)
        w_req = isinstance(w, nn.Parameter) and w.requires_grad
        b_req = isinstance(b, nn.Parameter) and b.requires_grad

        if w_req:
            if isinstance(mod, nn.Embedding) and not has_act[mod_name]:
                crashed = True
                crash_reason = f"embedding_none_activations_at_{mod_name}"
                break
            param_seen_bwd[w.data_ptr()] += 1
            if param_seen_bwd[w.data_ptr()] > 1:
                param_had_overwrite[w.data_ptr()] = True
            if has_act[mod_name]:
                param_has_norm[w.data_ptr()] = True
        if b_req:
            param_seen_bwd[b.data_ptr()] += 1
            if param_seen_bwd[b.data_ptr()] > 1:
                param_had_overwrite[b.data_ptr()] = True
            has_bias_grad[mod_name] = True
            param_has_norm[b.data_ptr()] = True

        if mod_name in block_heads:
            if clipping_style == "all-layer":
                active_norms = [pid for pid, present in param_has_norm.items() if present]
                if not active_norms:
                    crashed = True
                    crash_reason = f"empty_norm_stack_at_{mod_name}"
                    break
                for ln, lm in named_layers:
                    lw = getattr(lm, "weight", None)
                    lb = getattr(lm, "bias", None)
                    if isinstance(lw, nn.Parameter) and lw.requires_grad and has_act[ln] and param_has_norm[lw.data_ptr()]:
                        has_act[ln] = False
                        param_priv_accum_count[lw.data_ptr()] += 1
                    if isinstance(lb, nn.Parameter) and lb.requires_grad and has_bias_grad[ln] and param_has_norm[lb.data_ptr()]:
                        has_bias_grad[ln] = False
                        param_priv_accum_count[lb.data_ptr()] += 1
                param_has_norm.clear()

            elif clipping_style == "layer-wise":
                lpids = [
                    p.data_ptr()
                    for p in mod.parameters(recurse=False)
                    if p.requires_grad and param_has_norm[p.data_ptr()]
                ]
                if not lpids:
                    crashed = True
                    crash_reason = f"empty_layer_norm_stack_at_{mod_name}"
                    break
                if w_req and has_act[mod_name] and param_has_norm[w.data_ptr()]:
                    has_act[mod_name] = False
                    param_priv_accum_count[w.data_ptr()] += 1
                if b_req and has_bias_grad[mod_name] and param_has_norm[b.data_ptr()]:
                    has_bias_grad[mod_name] = False
                    param_priv_accum_count[b.data_ptr()] += 1
                param_has_norm.clear()

            elif clipping_style == "param-wise":
                if w_req and has_act[mod_name] and param_has_norm[w.data_ptr()]:
                    has_act[mod_name] = False
                    param_priv_accum_count[w.data_ptr()] += 1
                if b_req and has_bias_grad[mod_name] and param_has_norm[b.data_ptr()]:
                    has_bias_grad[mod_name] = False
                    param_priv_accum_count[b.data_ptr()] += 1
                param_has_norm.clear()

    max_accum = max(param_priv_accum_count.values()) if param_priv_accum_count else 0
    any_overwrite = (
        any(param_had_overwrite.values())
        or any(c > 1 for c in fwd_counts.values())
        or bool(tied_modules)
    )
    lingering_carryover = (not crashed) and (
        any(has_bias_grad.values()) or any(param_has_norm.values())
    )

    if crashed:
        pred_cls = "CRASH"
    elif max_accum > 1:
        pred_cls = "SILENT_BREACH"
    elif any_overwrite:
        pred_cls = "SILENT_CORRUPT_ONLY"
    else:
        pred_cls = "EXACT"

    return {
        "predicted_class": pred_cls,
        "predicted_carryover": bool(lingering_carryover),
        "max_private_grad_accum": int(max_accum),
        "max_module_reuse": int(max(fwd_counts.values())) if fwd_counts else 0,
        "n_tied_modules": len(tied_modules),
        "n_block_heads": len(block_heads),
        "first_block_head": layer_names[0],
        "crash_reason": crash_reason,
    }
