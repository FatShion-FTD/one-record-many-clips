#!/usr/bin/env python3
"""Minimal standalone reproducers for silent DP-SGD failures under weight sharing.

Run CPU-only synthetic verification (<5 seconds, zero downloads):
    python scripts/minimal_reproducers.py --synthetic-only

Run pretrained HuggingFace reproducers (single GPU recommended):
    python scripts/minimal_reproducers.py --device cuda:0 --case all
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Dict

import torch
import torch.nn as nn
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from dp_shared import (  # noqa: E402
    ExactDPLoopedGhost,
    ExactDPTiedGhost,
    FailClosedSharingGuard,
    predict_fastdp_outcome,
)


class _TinyLoopedNet(nn.Module):
    """Minimal R-pass cross-layer shared transformer block (mirrors ALBERT / looped LLMs)."""

    def __init__(self, d: int = 16, R: int = 6):
        super().__init__()
        self.R = R
        self.shared_proj = nn.Linear(d, d, bias=True)
        self.shared_norm = nn.LayerNorm(d)
        self.register_buffer("target", torch.linspace(-2.0, 2.0, d).view(1, 1, d))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = x
        for _ in range(self.R):
            h = self.shared_norm(h + 0.5 * torch.tanh(self.shared_proj(h)))
        return (h - self.target).pow(2).sum()


class _TinyTiedLM(nn.Module):
    """Minimal 2-way tied vocabulary embedding + output head (mirrors GPT-2 / SmolLM2)."""

    def __init__(self, vocab: int = 128, d: int = 16):
        super().__init__()
        self.emb = nn.Embedding(vocab, d)
        self.head = nn.Linear(d, vocab, bias=False)
        self.head.weight = self.emb.weight

    def forward(self, ids: torch.Tensor) -> torch.Tensor:
        h = self.emb(ids)
        logits = self.head(h)
        return F.cross_entropy(logits[:, :-1].reshape(-1, logits.shape[-1]), ids[:, 1:].reshape(-1))


def run_synthetic_suite() -> Dict[str, object]:
    """Run fast, zero-download CPU reproducers demonstrating breaches, Exact Ghost, and Guard."""
    torch.manual_seed(0)
    results: Dict[str, object] = {}

    # 1. Synthetic fastDP per-firing sensitivity breach (R=6 shared block, bias-only layer-wise)
    from fastDP import PrivacyEngine

    net = _TinyLoopedNet(d=16, R=6)
    for n, p in net.named_parameters():
        p.requires_grad_(".bias" in n)
    x = torch.randn(1, 8, 16)

    net.zero_grad()
    net(x).backward()
    g_exact = torch.cat([p.grad.detach().reshape(-1) for p in net.parameters() if p.requires_grad])
    net.zero_grad()

    opt = torch.optim.SGD([p for p in net.parameters() if p.requires_grad], lr=1.0)
    pe = PrivacyEngine(
        net,
        batch_size=1,
        sample_size=100,
        epochs=1,
        noise_multiplier=0.0,
        max_grad_norm=1.0,
        clipping_fn="automatic",
        clipping_style="layer-wise",
        clipping_mode="MixOpt",
    )
    pe.attach(opt)
    net(x).backward()
    g_fastdp = torch.cat([p.private_grad.detach().reshape(-1) for p in net.parameters() if p.requires_grad])
    rho = float(g_fastdp.norm().item())
    cos = float(F.cosine_similarity(g_fastdp.unsqueeze(0), g_exact.unsqueeze(0)).item())
    pe.detach()
    print(f"[Synthetic 1] fastDP layer-wise bias breach (R=6): rho={rho:.2f}x C (bound <= 1.0), cos={cos:.3f}")
    assert rho > 2.0, f"Expected sensitivity breach > 2.0x C, got {rho}"
    results["synthetic_fastdp_looped_rho"] = rho

    # 2. FailClosedSharingGuard blocks both tied storage and multi-pass reuse before first update
    tied = _TinyTiedLM()
    tied_blocked = False
    try:
        FailClosedSharingGuard(tied)
    except ValueError as e:
        tied_blocked = True
        print(f"[Synthetic 2a] FailClosedSharingGuard blocked tied LM at attach time: {e}")
    assert tied_blocked

    looped = _TinyLoopedNet(d=16, R=4)
    guard = FailClosedSharingGuard(looped)
    looped_blocked = False
    try:
        looped(x)
    except ValueError as e:
        looped_blocked = True
        print(f"[Synthetic 2b] FailClosedSharingGuard blocked R=4 looped reuse on forward: {e}")
    finally:
        guard.remove()
    assert looped_blocked

    # 3. ExactDPTiedGhost & ExactDPLoopedGhost exactness (< 1e-5 vs sequential autograd)
    tied = _TinyTiedLM(vocab=64, d=16)
    ids = torch.randint(0, 64, (4, 12))
    ref_norms = []
    for b in range(4):
        tied.zero_grad()
        loss_b = tied(ids[b : b + 1])
        (gw,) = torch.autograd.grad(loss_b, (tied.emb.weight,))
        ref_norms.append(float(gw.norm().item()))
    ghost_tied = ExactDPTiedGhost(tied.emb, tied.head, loss_scale=4.0)
    ghost_tied.start_capture()
    tied.zero_grad()
    tied(ids).backward()
    got_norms = ghost_tied.per_sample_sq_norm().sqrt().tolist()
    ghost_tied.remove()
    rel_err_tied = max(abs(a - b) / max(b, 1e-8) for a, b in zip(got_norms, ref_norms))
    print(f"[Synthetic 3a] ExactDPTiedGhost max relative norm error: {rel_err_tied:.2e} (< 1e-5)")
    assert rel_err_tied < 1e-5

    looped2 = _TinyLoopedNet(d=16, R=4)
    xb = torch.randn(4, 6, 16)
    ref_l = []
    for b in range(4):
        looped2.zero_grad()
        loss_b = looped2(xb[b : b + 1])
        gw, gb = torch.autograd.grad(loss_b, (looped2.shared_proj.weight, looped2.shared_proj.bias))
        ref_l.append(float((gw.pow(2).sum() + gb.pow(2).sum()).sqrt().item()))
    ghost_loop = ExactDPLoopedGhost(looped2.shared_proj, loss_scale=1.0)
    ghost_loop.start_capture()
    looped2.zero_grad()
    looped2(xb).backward()
    got_l = ghost_loop.per_sample_sq_norm().sqrt().tolist()
    ghost_loop.remove()
    rel_err_loop = max(abs(a - b) / max(b, 1e-8) for a, b in zip(got_l, ref_l))
    print(f"[Synthetic 3b] ExactDPLoopedGhost max relative norm error: {rel_err_loop:.2e} (< 1e-5)")
    assert rel_err_loop < 1e-5

    # 4. Trace-based block-head detector
    pred = predict_fastdp_outcome(
        _TinyLoopedNet(d=16, R=4),
        {"x": torch.randn(1, 6, 16)},
        clipping_style="all-layer",
        clipping_fn="automatic",
        forward_fn=lambda m, b: m(b["x"]),
    )
    print(f"[Synthetic 4] Trace-based detector on R=4 looped block: {pred['predicted_class']} (max_accum={pred['max_private_grad_accum']})")
    assert pred["predicted_class"] == "SILENT_BREACH"
    results["all_synthetic_passed"] = True
    return results


def run_hf_reproducers(device: str, case: str) -> None:
    """Run compact pretrained HuggingFace reproducers matching the paper's exact settings."""
    from dp_shared.audit_utils import (
        build_hf_model,
        disable_all_dropout,
        probe_fastdp_cell,
        probe_opacus_mode,
        tokenize_records,
    )
    from fastDP import PrivacyEngine
    from transformers import AutoModelForCausalLM, AutoModelForSeq2SeqLM, AutoTokenizer

    sample_rec = [{"corpus": "sst2", "text_a": "A remarkably clear and concise film.", "text_b": None, "label": 1}]

    if case in ("all", "albert_qv", "albert_bitfit"):
        tok = AutoTokenizer.from_pretrained("albert/albert-base-v2")
        batches = tokenize_records(tok, sample_rec, "seq_cls", device, max_length=64)
        if case in ("all", "albert_qv"):
            r = probe_fastdp_cell(
                model_builder=lambda: build_hf_model("albert/albert-base-v2", "seq_cls", "attn_qv", device),
                corpus_batches=batches,
                clipping_style="all-layer",
                clipping_fn="automatic",
                device=device,
                C=1.0,
                n_ref=1,
            )
            print(f"[HF ALBERT shipped --attention_only (Attn-QV)] rho={r['sens_med']:.2f}x C, cos={r['cos_vs_raw']:.3f}")
        if case in ("all", "albert_bitfit"):
            r = probe_fastdp_cell(
                model_builder=lambda: build_hf_model("albert/albert-base-v2", "seq_cls", "bitfit_all_bias", device),
                corpus_batches=batches,
                clipping_style="layer-wise",
                clipping_fn="automatic",
                device=device,
                C=1.0,
                n_ref=1,
            )
            print(f"[HF ALBERT layer-wise DP-BiTFiT] rho={r['sens_med']:.2f}x C, cos={r['cos_vs_raw']:.3f}")

    if case in ("all", "smollm2_tied"):
        tok = AutoTokenizer.from_pretrained("HuggingFaceTB/SmolLM2-135M")
        tok.pad_token = tok.eos_token
        m = AutoModelForCausalLM.from_pretrained("HuggingFaceTB/SmolLM2-135M").to(device).train()
        disable_all_dropout(m)
        for p in m.parameters():
            p.requires_grad_(False)
        m.get_input_embeddings().weight.requires_grad_(True)
        ids = tok("Privacy auditing verifies whether differentially private optimizers enforce their clip bound.", return_tensors="pt").input_ids.to(device)
        opt = torch.optim.SGD([m.get_input_embeddings().weight], lr=1.0)
        pe = PrivacyEngine(
            m, batch_size=1, sample_size=100, epochs=1, noise_multiplier=0.0,
            max_grad_norm=1.0, clipping_fn="automatic", clipping_style="all-layer", clipping_mode="MixOpt",
        )
        pe.attach(opt)
        m(input_ids=ids, labels=ids).loss.backward()
        rho = float(m.get_input_embeddings().weight.private_grad.norm().item())
        pe.detach()
        print(f"[HF SmolLM2-135M tied embedding-only (unmodified)] rho={rho:.2f}x C (bound <= 1.0)")

    if case in ("all", "gpt2_tied"):
        # Under Transformers 4.54.1, fastDP 2.0.0's outdated GPT-2 forward swap raises a
        # `cache_position` TypeError; disabling that forward swap leaves clipping hooks intact.
        import fastDP.transformers_support as ts

        tok = AutoTokenizer.from_pretrained("openai-community/gpt2")
        tok.pad_token = tok.eos_token
        m = AutoModelForCausalLM.from_pretrained("openai-community/gpt2").to(device).train()
        disable_all_dropout(m)
        for p in m.parameters():
            p.requires_grad_(False)
        m.get_input_embeddings().weight.requires_grad_(True)
        ids = tok("Privacy auditing verifies whether differentially private optimizers enforce their clip bound.", return_tensors="pt").input_ids.to(device)
        opt = torch.optim.SGD([m.get_input_embeddings().weight], lr=1.0)
        orig_swap = ts.forward_swapper
        ts.forward_swapper = lambda *args, **kwargs: None
        try:
            pe = PrivacyEngine(
                m, batch_size=1, sample_size=100, epochs=1, noise_multiplier=0.0,
                max_grad_norm=1.0, clipping_fn="automatic", clipping_style="all-layer", clipping_mode="MixOpt",
            )
            pe.attach(opt)
        finally:
            ts.forward_swapper = orig_swap
        m(input_ids=ids, labels=ids).loss.backward()
        rho = float(m.get_input_embeddings().weight.private_grad.norm().item())
        pe.detach()
        print(f"[HF GPT-2 tied embedding-only (swap bypassed)] rho={rho:.2f}x C (bound <= 1.0)")

    if case in ("all", "opacus_t5"):
        tok = AutoTokenizer.from_pretrained("google-t5/t5-small")
        enc = tok("summarize: privacy auditing for shared weights", return_tensors="pt").to(device)
        dec = tok("privacy auditing", return_tensors="pt").input_ids.to(device)
        batch = {"input_ids": enc["input_ids"], "attention_mask": enc["attention_mask"], "labels": dec}

        def _build_t5():
            m = AutoModelForSeq2SeqLM.from_pretrained("google-t5/t5-small").to(device).train()
            disable_all_dropout(m)
            return m

        res = probe_opacus_mode(_build_t5, [("t5", batch)], mode="hooks", device=device, C=1.0)
        print(f"[HF Opacus 1.6.0 on T5-small] rho={res['sens_med']:.3f}x C, rel_err={res['rel_err_vs_exact']:.4f}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Minimal reproducers for weight-sharing DP-SGD failures.")
    parser.add_argument("--synthetic-only", action="store_true", help="Run fast zero-download CPU synthetic reproducers.")
    parser.add_argument("--device", type=str, default="cuda:0" if torch.cuda.is_available() else "cpu")
    parser.add_argument(
        "--case",
        type=str,
        default="all",
        choices=["all", "albert_qv", "albert_bitfit", "smollm2_tied", "gpt2_tied", "opacus_t5"],
    )
    args = parser.parse_args()

    run_synthetic_suite()
    if not args.synthetic_only:
        run_hf_reproducers(args.device, args.case)


if __name__ == "__main__":
    main()
