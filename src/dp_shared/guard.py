"""Drop-in fail-closed weight-sharing guard for single-slot DP-SGD hook engines."""

from __future__ import annotations

from collections import defaultdict
from typing import Any, Dict, Iterable, List, Optional, Tuple, Type

import torch.nn as nn


def _default_supported_types() -> Tuple[Type[nn.Module], ...]:
    """Return supported trainable layer types (matching fastDP when installed)."""
    try:
        from fastDP.supported_layers_grad_samplers import (
            _supported_layers_norm_sample_AND_clipping,
        )
        return tuple(_supported_layers_norm_sample_AND_clipping)
    except Exception:
        return (nn.Linear, nn.Embedding, nn.LayerNorm, nn.Conv1d, nn.Conv2d)


class FailClosedSharingGuard:
    """Drop-in fail-closed guard protecting single-slot DP-SGD hook engines.

    Detects both weight-sharing hazards before the first private update:
      1. Attachment-time shared-storage check (`Parameter.data_ptr`) across
         distinct supported trainable modules (tied embeddings/heads or aliases).
      2. Per-step forward invocation counter halting execution whenever any
         trainable supported module executes more than once in one forward pass
         (cross-layer sharing, Siamese encoders, recurrent-depth looped LLMs).

    Call ``reset_step()`` between micro-batches or steps (for gradient accumulation)
    and ``remove()`` when detaching the guard.
    """

    def __init__(
        self,
        model: nn.Module,
        supported_types: Optional[Iterable[Type[nn.Module]]] = None,
    ):
        self.model = model
        self.handles: List[Any] = []
        self._call_counts: Dict[str, int] = defaultdict(int)
        types_tuple = (
            tuple(supported_types) if supported_types is not None else _default_supported_types()
        )
        self._supported = [
            (n, m)
            for n, m in model.named_modules()
            if isinstance(m, types_tuple)
            and any(p.requires_grad for p in m.parameters(recurse=False))
        ]

        # 1. Attachment-time shared-storage check (tied or aliased weights)
        seen_ptrs: Dict[int, str] = {}
        for n, m in self._supported:
            for pn, p in m.named_parameters(recurse=False):
                if not p.requires_grad:
                    continue
                ptr = p.data_ptr()
                if ptr in seen_ptrs:
                    raise ValueError(
                        f"FailClosedSharingGuard: Tied parameter detected across "
                        f"'{seen_ptrs[ptr]}' and '{n}.{pn}'. Single-slot hook clipping "
                        "is unsound under parameter aliasing; untie weights or use "
                        "ExactDPTiedGhost."
                    )
                seen_ptrs[ptr] = f"{n}.{pn}"

        # 2. Per-step forward invocation counter (multi-pass module reuse)
        for n, m in self._supported:
            def _mk_fwd(name: str):
                def _hook(_mod, _inp, _out):
                    self._call_counts[name] += 1
                    if self._call_counts[name] > 1:
                        raise ValueError(
                            f"FailClosedSharingGuard: Module '{name}' invoked "
                            f"{self._call_counts[name]} times in one forward pass. "
                            "Single-slot hook engines overwrite per-layer buffers under "
                            "module reuse; use ExactDPLoopedGhost or deduplicated hooks."
                        )
                return _hook

            self.handles.append(m.register_forward_hook(_mk_fwd(n)))

    def reset_step(self) -> None:
        """Reset per-module forward invocation counters between micro-batches or steps."""
        self._call_counts.clear()

    def remove(self) -> None:
        """Remove all forward hooks attached by this guard."""
        for h in self.handles:
            h.remove()
        self.handles.clear()
