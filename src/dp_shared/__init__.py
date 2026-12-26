"""Exact DP-SGD primitives, fail-closed guards, and static auditing for weight-shared transformers."""

from .exact_ghost import (
    ExactDPLoopedGhost,
    ExactDPLoopedGhostLinear,
    ExactDPLoRALinear,
    ExactDPTiedGhost,
    StandardLoRALinear,
    attach_standard_lora,
    fdp_clt_epsilon,
    opacus_rdp_epsilon,
    p_value_DP_audit,
    rdp_epsilon_exact,
)
from .guard import FailClosedSharingGuard
from .predictor import predict_fastdp_outcome

__all__ = [
    "ExactDPTiedGhost",
    "ExactDPLoopedGhost",
    "ExactDPLoopedGhostLinear",
    "ExactDPLoRALinear",
    "StandardLoRALinear",
    "FailClosedSharingGuard",
    "attach_standard_lora",
    "fdp_clt_epsilon",
    "opacus_rdp_epsilon",
    "p_value_DP_audit",
    "predict_fastdp_outcome",
    "rdp_epsilon_exact",
]
