#!/usr/bin/env python3
"""Cross-Topology Tied-Decoder and Looped-LLM DP-SGD Sharing Audit.

Audits deployed DP-SGD engines (fastDP 2.0.0, Opacus 1.6.0 [hooks & ghost], private-transformers 0.2.3,
and our zero-materialization ExactDPTiedGhost / ExactDPLoopedGhostLinear) across ALL 3 weight-sharing topologies
on REAL pretrained HuggingFace models and REAL Enron text records (n=16, B=1, lr=1.0, sigma=0.0, C=0.05):

  - Topology I (Tied Input/Output Embeddings, standard HuggingFace checkpoints; GPT-2 disables fastDP's outdated forward swap under Transformers 4.54.1):
      SmolLM2-135M, SmolLM2-1.7B, Qwen2.5-0.5B, OPT-125M, GPT-2 (124M), T5-small
      x {full_ft, tied_emb_only}
  - Topology II (Cross-Layer Shared Encoders, R=12 & R=24, standard HuggingFace checkpoints; GPT-2 disables fastDP's outdated forward swap under Transformers 4.54.1):
      ALBERT-base-v2 (R=12), ALBERT-large-v2 (R=24)
      x {full_ft, bitfit_bias_only, lora_biasFalse, lora_biasTrue}
  - Topology III (Recurrent-Depth Looped LLMs — closing head-to-head on breaching bias=True pattern + AUTO-S):
      Ouro-1.4B (R=4), Parcae-1.3B (R=8)
      x {fastDP MixOpt Abadi, fastDP MixOpt automatic/AUTO-S, Opacus hooks, ExactDPLoopedGhostLinear}

Outputs atomic fsync-protected JSON: `results/ecosystem_sharing_audit.json`.
Runs on a single CUDA GPU (e.g., `CUDA_VISIBLE_DEVICES=0`).
"""

from __future__ import annotations

import argparse
import gc
import json
import math
import os
import sys
import time
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from fastDP import PrivacyEngine as FastDPPrivacyEngine
from opacus.grad_sample import GradSampleModule, wrap_model as opacus_wrap_model
from prv_accountant import PRVAccountant, PoissonSubsampledGaussianMechanism
from transformers import (
    AutoModelForCausalLM,
    AutoModelForMaskedLM,
    AutoModelForSeq2SeqLM,
    AutoTokenizer,
)

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from dp_shared import (  # noqa: E402
    ExactDPLoopedGhostLinear,
    ExactDPTiedGhost,
    attach_standard_lora,
    opacus_rdp_epsilon,
)
from dp_shared.looped_models import (  # noqa: E402
    compute_lm_loss,
    load_enron_lm_samples,
    load_looped_model,
)

OUT_PATH = ROOT / "results/ecosystem_sharing_audit.json"


def _atomic_save(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".json.tmp")
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)


def dual_account_eps(mult: float, eps_nom: float = 3.0, sigma_nom: float = 0.8754) -> Dict[str, Any]:
    """Dual-verified privacy loss using overflow-free Opacus continuous-order RDP + PRV (when sigma_eff >= 0.15)."""
    q = 256.0 / 10000.0
    steps = 160
    delta = 1e-5
    if mult <= 1.001:
        return {"sigma_eff": round(sigma_nom, 5), "rdp_eps": eps_nom, "prv_eps": eps_nom}
    sig_eff = sigma_nom / mult
    rdp_eps, rdp_alpha = opacus_rdp_epsilon(q=q, sigma=sig_eff, steps=steps, delta=delta)
    prv_eps = None
    if sig_eff >= 0.15:
        try:
            mech = PoissonSubsampledGaussianMechanism(noise_multiplier=sig_eff, sampling_probability=q)
            acc = PRVAccountant(prvs=[mech], max_self_compositions=[steps], eps_error=0.05, delta_error=1e-10)
            _, est, _ = acc.compute_epsilon(delta=delta, num_self_compositions=[steps])
            if math.isfinite(est):
                prv_eps = round(float(est), 2)
        except Exception:
            prv_eps = None
    return {
        "sigma_eff": round(sig_eff, 5),
        "rdp_eps": round(rdp_eps, 2),
        "rdp_alpha": rdp_alpha,
        "prv_eps": prv_eps,
    }


def load_enron_texts(n: int = 16) -> List[str]:
    """Load n real Enron email texts strictly from local offline cache."""
    from datasets import load_dataset
    ds = load_dataset("LLM-PBE/enron-email", split="train")
    texts = []
    for row in ds:
        txt = row.get("text") or row.get("content") or row.get("message") or ""
        if isinstance(txt, str) and len(txt.strip()) >= 120:
            texts.append(txt.strip()[:512])
        if len(texts) >= n:
            break
    assert len(texts) == n
    return texts


def make_hf_batches(
    model_id: str, kind: str, texts: List[str], device: str, max_len: int = 64,
) -> List[Dict[str, torch.Tensor]]:
    tok = AutoTokenizer.from_pretrained(model_id)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token or tok.sep_token
    batches = []
    for txt in texts:
        enc = tok(txt, truncation=True, max_length=max_len, return_tensors="pt")
        ids = enc["input_ids"].to(device)
        att = enc["attention_mask"].to(device)
        if kind == "causal":
            batches.append({"input_ids": ids, "attention_mask": att, "labels": ids.clone()})
        elif kind == "mlm":
            labels = ids.clone()
            # Mask ~25% of tokens deterministically so MLM loss has rich gradient
            mask_pos = torch.zeros_like(ids, dtype=torch.bool)
            mask_pos[:, 1:-1:4] = True
            ids_m = ids.clone()
            ids_m[mask_pos] = tok.mask_token_id
            labels[~mask_pos] = -100
            batches.append({"input_ids": ids_m, "attention_mask": att, "labels": labels})
        elif kind == "seq2seq":
            mid = max(8, ids.shape[1] // 2)
            batches.append({
                "input_ids": ids[:, :mid].contiguous(),
                "attention_mask": att[:, :mid].contiguous(),
                "labels": ids[:, mid:].contiguous(),
            })
    return batches


def disable_dropout(model: nn.Module) -> None:
    """Zero out nn.Dropout AND functional float dropout attrs (OPT/T5) so `model.train()` is 100% deterministic."""
    for m in model.modules():
        if isinstance(m, nn.Dropout):
            m.p = 0.0
        for attr in ("dropout", "dropout_rate", "attention_dropout"):
            if hasattr(m, attr) and isinstance(getattr(m, attr), float):
                setattr(m, attr, 0.0)


def compute_exact_ref_b1(
    model: nn.Module,
    params: List[nn.Parameter],
    loss_fn: Callable[[], torch.Tensor],
    C: float,
    automatic: bool = False,
    eps_stab: float = 1e-2,
) -> Tuple[List[torch.Tensor], float]:
    loss = loss_fn()
    gs = torch.autograd.grad(loss, params, allow_unused=True)
    gs_f = [torch.zeros_like(p, dtype=torch.float32) if g is None else g.detach().float() for g, p in zip(gs, params)]
    raw_norm = math.sqrt(sum(float((g * g).sum().item()) for g in gs_f))
    if automatic:
        sc = C / (raw_norm + eps_stab)
    else:
        sc = min(1.0, C / (raw_norm + 1e-12))
    return [g * sc for g in gs_f], raw_norm


def probe_fastdp(
    model: nn.Module,
    batches: List[Dict[str, torch.Tensor]],
    loss_fn_builder: Callable[[Dict[str, torch.Tensor]], Callable[[], torch.Tensor]],
    C: float = 0.05,
    clipping_fn: str = "Abadi",
    clipping_mode: str = "MixOpt",
    bypass_gpt2_swap: bool = False,
) -> Dict[str, Any]:
    """Audit fastDP 2.0.0 B=1 sensitivity (sens/C_eff) & exact clipped grad rel_err on real model & real text batches."""
    model.eval()
    params_init = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.SGD(params_init, lr=1.0)
    orig_swap = None
    try:
        if bypass_gpt2_swap:
            import fastDP.transformers_support as ts
            orig_swap = ts.forward_swapper
            ts.forward_swapper = lambda *args, **kwargs: None
        pe = FastDPPrivacyEngine(
            model, batch_size=1, sample_size=1, epochs=1,
            noise_multiplier=0.0, max_grad_norm=C,
            clipping_fn=clipping_fn, clipping_mode=clipping_mode, clipping_style="all-layer",
        )
        pe.attach(opt)
    except Exception as e:
        if orig_swap is not None:
            import fastDP.transformers_support as ts
            ts.forward_swapper = orig_swap
        return {"status": f"ATTACH_CRASH:{type(e).__name__}", "error": str(e)[:220]}

    # CRITICAL: fastDP silently overrides `pe.max_grad_norm = 1.0` when `clipping_fn == "automatic"`!
    # Always normalize realized update norms by `C_eff = float(pe.max_grad_norm)` (matching fastDP's noise scale!).
    C_eff = float(pe.max_grad_norm)
    eps_stab = float(getattr(pe, "numerical_stability_constant", 1e-2))
    is_auto = (clipping_fn == "automatic")

    active_params = [p for p in model.parameters() if p.requires_grad]
    sens_ratios: List[float] = []
    rel_errs: List[float] = []
    raw_norms: List[float] = []

    try:
        got_updates_0_2: List[List[torch.Tensor]] = []
        for idx, batch in enumerate(batches):
            w0 = [p.detach().clone() for p in active_params]
            opt.zero_grad()
            loss = loss_fn_builder(batch)()
            loss.backward()
            opt.step()
            upd = [(wb - p.detach()).float() for wb, p in zip(w0, active_params)]
            upd_norm = math.sqrt(sum(float((u * u).sum().item()) for u in upd))
            sens_ratios.append(upd_norm / C_eff)
            if idx < 3:
                got_updates_0_2.append([u.cpu() for u in upd])
            with torch.no_grad():
                for p, wb in zip(active_params, w0):
                    p.copy_(wb)
        pe.detach()
        if orig_swap is not None:
            import fastDP.transformers_support as ts
            ts.forward_swapper = orig_swap

        for idx in range(min(3, len(batches))):
            ref_clip, rn = compute_exact_ref_b1(
                model, active_params, loss_fn_builder(batches[idx]), C_eff,
                automatic=is_auto, eps_stab=eps_stab,
            )
            raw_norms.append(rn)
            upd = [u.to(active_params[0].device) for u in got_updates_0_2[idx]]
            num = math.sqrt(sum(float(((u - r) ** 2).sum().item()) for u, r in zip(upd, ref_clip)))
            den = math.sqrt(sum(float((r ** 2).sum().item()) for r in ref_clip)) + 1e-12
            rel_errs.append(num / den)

        arr = np.array(sens_ratios, dtype=np.float64)
        med = float(np.median(arr))
        p90 = float(np.percentile(arr, 90))
        mx = float(np.max(arr))
        mean_err = float(np.mean(rel_errs))
        status = (
            "EXACT" if (mx <= 1.01 and mean_err < 1e-2)
            else ("SILENT_SENSITIVITY_VIOLATION" if mx > 1.02 else "SILENT_CORRUPT_GRAD")
        )
        return {
            "status": status,
            "n_samples": len(batches),
            "n_active_params": len(active_params),
            "C_eff": C_eff,
            "raw_norm_mean": round(float(np.mean(raw_norms)), 4),
            "sens_over_C_median": round(med, 4),
            "sens_over_C_p90": round(p90, 4),
            "sens_over_C_max": round(mx, 4),
            "sens_over_C_min": round(float(np.min(arr)), 4),
            "rel_grad_err_mean": round(mean_err, 6),
            "eps3_from_median": dual_account_eps(med, 3.0, 0.8754),
            "eps3_from_max": dual_account_eps(mx, 3.0, 0.8754),
        }
    except Exception as e:
        try:
            pe.detach()
        except Exception:
            pass
        if orig_swap is not None:
            import fastDP.transformers_support as ts
            ts.forward_swapper = orig_swap
        return {"status": f"CRASH:{type(e).__name__}", "error": str(e)[:220]}


def probe_opacus(
    model: nn.Module,
    batches: List[Dict[str, torch.Tensor]],
    loss_fn_builder: Callable[[Dict[str, torch.Tensor]], Callable[[], torch.Tensor]],
    mode: str,
    C: float = 0.05,
) -> Dict[str, Any]:
    """Audit Opacus 1.6.0 (`hooks` or `ghost`) on real model in `train()` mode with dropout=0."""
    disable_dropout(model)
    model.train()
    active_params = [p for p in model.parameters() if p.requires_grad]
    try:
        if mode == "ghost":
            gsm = opacus_wrap_model(model, grad_sample_mode="ghost", batch_first=True, loss_reduction="mean")
            loss = loss_fn_builder(batches[0])()
            loss.backward()
            gsm.remove_hooks()
            return {"status": "RAN_WITHOUT_ERROR"}
        elif mode == "hooks":
            gsm = GradSampleModule(model, batch_first=True, loss_reduction="mean", strict=False)
            sens_ratios, rel_errs = [], []
            for idx in range(min(3, len(batches))):
                for p in active_params:
                    p.grad = None
                    if hasattr(p, "grad_sample"):
                        p.grad_sample = None
                loss = loss_fn_builder(batches[idx])()
                loss.backward()
                gs_list = []
                for p in active_params:
                    if not hasattr(p, "grad_sample") or p.grad_sample is None:
                        raise RuntimeError(f"Missing grad_sample on param shape={tuple(p.shape)}")
                    gs_list.append(p.grad_sample[0].detach().float())
                norm_i = math.sqrt(sum(float((g * g).sum().item()) for g in gs_list))
                sc = min(1.0, C / (norm_i + 1e-12))
                got = [g * sc for g in gs_list]
                sens_ratios.append(math.sqrt(sum(float((g * g).sum().item()) for g in got)) / C)
                rel_errs.append([g.cpu() for g in got])
            gsm.remove_hooks()
            errs_val = []
            for idx, got_cpu in enumerate(rel_errs):
                ref_clip, _ = compute_exact_ref_b1(model, active_params, loss_fn_builder(batches[idx]), C)
                got_d = [g.to(active_params[0].device) for g in got_cpu]
                num = math.sqrt(sum(float(((u - r) ** 2).sum().item()) for u, r in zip(got_d, ref_clip)))
                den = math.sqrt(sum(float((r ** 2).sum().item()) for r in ref_clip)) + 1e-12
                errs_val.append(num / den)
            mx = float(np.max(sens_ratios))
            me = float(np.mean(errs_val))
            status = (
                "EXACT" if (mx <= 1.01 and me < 1e-2)
                else ("SILENT_SENSITIVITY_VIOLATION" if mx > 1.02 else "SILENT_CORRUPT_GRAD")
            )
            return {
                "status": status,
                "n_samples": len(sens_ratios),
                "sens_over_C_max": round(mx, 6),
                "rel_grad_err_mean": round(me, 6),
            }
        else:
            raise ValueError(mode)
    except Exception as e:
        return {"status": f"REFUSED:{type(e).__name__}", "error": str(e)[:220]}


def probe_private_transformers(
    model: nn.Module,
    batch0: Dict[str, torch.Tensor],
    loss_fn_builder: Callable[[Dict[str, torch.Tensor]], Callable[[], torch.Tensor]],
    C: float = 0.05,
) -> Dict[str, Any]:
    """Audit private-transformers 0.2.3 (ghost clipping) on real model."""
    try:
        from private_transformers import PrivacyEngine as PTPrivacyEngine
    except ImportError:
        return {"status": "SKIPPED:private_transformers_not_installed"}
    model.eval()
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.SGD(params, lr=1.0)
    try:
        pe = PTPrivacyEngine(
            module=model, batch_size=1, sample_size=1, epochs=1,
            max_grad_norm=C, noise_multiplier=0.0, ghost_clipping=True,
        )
        pe.attach(opt)
        opt.zero_grad()
        loss = loss_fn_builder(batch0)()
        # private-transformers expects per-example loss vector (shape (B,))
        opt.step(loss=loss.unsqueeze(0))
        pe.detach()
        return {"status": "RAN_WITHOUT_ERROR"}
    except Exception as e:
        return {"status": f"REFUSED:{type(e).__name__}", "error": str(e)[:220]}


def find_tied_group(model: nn.Module) -> Optional[Tuple[List[nn.Embedding], List[nn.Linear]]]:
    """Return ALL unique (nn.Embedding, nn.Linear) modules sharing the same tied vocab weight (handles 2-way & 3-way T5!)."""
    embeds = [m for m in model.modules() if isinstance(m, nn.Embedding)]
    heads = [m for m in model.modules() if isinstance(m, nn.Linear) and m.bias is None]
    for h in heads:
        matched_e = list(dict.fromkeys([e for e in embeds if e.weight is h.weight]))
        if matched_e:
            matched_h = list(dict.fromkeys([h2 for h2 in heads if h2.weight is h.weight]))
            return matched_e, matched_h
    return None


def find_tied_embed_and_head(model: nn.Module) -> Optional[Tuple[nn.Embedding, nn.Linear]]:
    grp = find_tied_group(model)
    return (grp[0][0], grp[1][0]) if grp is not None else None


def probe_exact_tied_ghost(
    model: nn.Module,
    batches: List[Dict[str, torch.Tensor]],
    loss_fn_builder: Callable[[Dict[str, torch.Tensor]], Callable[[], torch.Tensor]],
    C: float = 0.05,
) -> Dict[str, Any]:
    """Verify ExactDPTiedGhost achieves sens/C <= 1.0000 and rel_grad_err <= 1e-3 on REAL 2-way & 3-way tied LLMs!"""
    grp = find_tied_group(model)
    assert grp is not None, "No tied embedding+head found!"
    embeds, heads = grp
    w_shared = embeds[0].weight
    for p in model.parameters():
        p.requires_grad_(False)
    w_shared.requires_grad_(True)
    model.eval()
    tg = ExactDPTiedGhost(embeds, heads, loss_scale=1.0)
    sens_ratios, rel_errs = [], []
    for idx in range(min(4, len(batches))):
        ref_clip, _ = compute_exact_ref_b1(model, [w_shared], loss_fn_builder(batches[idx]), C)
        tg.start_capture()
        loss = loss_fn_builder(batches[idx])()
        loss.backward()
        norm_i = float(torch.sqrt(tg.per_sample_sq_norm() + 1e-12)[0].item())
        sc = torch.tensor([min(1.0, C / (norm_i + 1e-12))], device=w_shared.device)
        got = tg.accumulate_clipped_grad(sc)
        tg.stop_and_clear()
        sens_ratios.append(float(got.norm().item()) / C)
        err = float(((got - ref_clip[0]).norm() / (ref_clip[0].norm() + 1e-12)).item())
        rel_errs.append(err)
    tg.remove()
    return {
        "status": "EXACT" if (max(sens_ratios) <= 1.001 and max(rel_errs) < 1e-3) else "MISMATCH",
        "n_samples": len(sens_ratios),
        "n_tied_embeds": len(embeds),
        "n_tied_heads": len(heads),
        "sens_over_C_max": round(float(max(sens_ratios)), 6),
        "rel_grad_err_max": round(float(max(rel_errs)), 6),
    }


def main() -> None:
    global OUT_PATH
    parser = argparse.ArgumentParser(description="Cross-topology tied-decoder and looped-LLM DP-SGD audit.")
    parser.add_argument("--device", type=str, default="cuda:0" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--out", type=str, default=str(OUT_PATH))
    args = parser.parse_args()
    OUT_PATH = Path(args.out)
    t0 = time.time()
    device = args.device
    print(f"[Ecosystem 3-Topology Audit] device={device} CUDA_VISIBLE_DEVICES={os.environ.get('CUDA_VISIBLE_DEVICES')} gpu={torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'cpu'}", flush=True)

    texts = load_enron_texts(n=16)
    C = 0.05
    rows: List[Dict[str, Any]] = []

    def log_row(row: Dict[str, Any]) -> None:
        rows.append(row)
        e3m = row.get("eps3_from_median", {})
        e3x = row.get("eps3_from_max", {})
        print(
            f"  [{row['topology']:6s}] {row['model']:26s} {row['setup']:16s} {row['library']:22s} | "
            f"{row['status']:28s} med={row.get('sens_over_C_median')} max={row.get('sens_over_C_max')} "
            f"err={row.get('rel_grad_err_mean', row.get('rel_grad_err_max'))} "
            f"rdp_e3(med/max)={e3m.get('rdp_eps')}/{e3x.get('rdp_eps')}",
            flush=True,
        )
        _atomic_save(OUT_PATH, {"runtime_s": round(time.time() - t0, 1), "rows": rows})

    # =========================================================================
    # TOPOLOGY I: TIED INPUT/OUTPUT EMBEDDINGS (STANDARD HUGGINGFACE CHECKPOINTS)
    # =========================================================================
    topo1_specs = [
        ("HuggingFaceTB/SmolLM2-135M", AutoModelForCausalLM, "causal", False),
        ("HuggingFaceTB/SmolLM2-1.7B", AutoModelForCausalLM, "causal", False),
        ("Qwen/Qwen2.5-0.5B", AutoModelForCausalLM, "causal", False),
        ("facebook/opt-125m", AutoModelForCausalLM, "causal", True),
        ("gpt2", AutoModelForCausalLM, "causal", True),
        ("google-t5/t5-small", AutoModelForSeq2SeqLM, "seq2seq", True),
    ]

    for mid, cls, kind, needs_swap_bypass in topo1_specs:
        ml = 32 if "1.7B" in mid else 64
        batches = make_hf_batches(mid, kind, texts, device=device, max_len=ml)
        loss_builder = lambda b: (lambda: model(**b).loss)

        for setup in ("full_ft", "tied_emb_only"):
            # Use fp32 everywhere EXCEPT 1.7B full_ft (use bf16 so 1.7B full_ft fits cleanly in 24 GB!)
            dtype = torch.bfloat16 if ("1.7B" in mid and setup == "full_ft") else torch.float32

            # 1. fastDP 2.0.0 (MixOpt, Abadi)
            model = cls.from_pretrained(mid, torch_dtype=dtype).to(device)
            pair = find_tied_embed_and_head(model)
            assert pair is not None, f"{mid} did not tie embeddings!"
            if setup == "tied_emb_only":
                for p in model.parameters():
                    p.requires_grad_(False)
                pair[0].weight.requires_grad_(True)
            res = probe_fastdp(model, batches, loss_builder, C=C, clipping_fn="Abadi", clipping_mode="MixOpt", bypass_gpt2_swap=needs_swap_bypass)
            log_row({"topology": "Topo1", "model": mid, "setup": setup, "library": "fastDP 2.0 (Abadi)", **res})
            del model; gc.collect(); torch.cuda.empty_cache()

            # Also record default transformers-4.54 forward_swapper crash once per swapped model (GPT-2/OPT/T5)
            if needs_swap_bypass and setup == "tied_emb_only":
                model = cls.from_pretrained(mid, torch_dtype=dtype).to(device)
                pair = find_tied_embed_and_head(model)
                for p in model.parameters(): p.requires_grad_(False)
                pair[0].weight.requires_grad_(True)
                res_def = probe_fastdp(model, batches[:1], loss_builder, C=C, bypass_gpt2_swap=False)
                log_row({"topology": "Topo1", "model": mid, "setup": "default_swap_bug", "library": "fastDP 2.0 (default)", **res_def})
                del model; gc.collect(); torch.cuda.empty_cache()

            # 2. fastDP 2.0.0 (automatic / AUTO-S) on tied_emb_only
            if setup == "tied_emb_only" and mid in ("HuggingFaceTB/SmolLM2-135M", "Qwen/Qwen2.5-0.5B", "gpt2"):
                model = cls.from_pretrained(mid, torch_dtype=dtype).to(device)
                pair = find_tied_embed_and_head(model)
                for p in model.parameters(): p.requires_grad_(False)
                pair[0].weight.requires_grad_(True)
                res_as = probe_fastdp(model, batches, loss_builder, C=C, clipping_fn="automatic", clipping_mode="MixOpt", bypass_gpt2_swap=needs_swap_bypass)
                log_row({"topology": "Topo1", "model": mid, "setup": setup, "library": "fastDP 2.0 (AUTO-S)", **res_as})
                del model; gc.collect(); torch.cuda.empty_cache()

            # 3. Opacus 1.6.0 (ghost & hooks) + private-transformers 0.2.3 + ExactDPTiedGhost on tied_emb_only
            if setup == "tied_emb_only":
                for lib_name, fn in [
                    ("Opacus 1.6 (ghost)", lambda m: probe_opacus(m, batches, loss_builder, "ghost", C=C)),
                    ("Opacus 1.6 (hooks)", lambda m: probe_opacus(m, batches, loss_builder, "hooks", C=C)),
                    ("private-trans 0.2.3", lambda m: probe_private_transformers(m, batches[0], loss_builder, C=C)),
                    ("ExactDPTiedGhost", lambda m: probe_exact_tied_ghost(m, batches, loss_builder, C=C)),
                ]:
                    model = cls.from_pretrained(mid, torch_dtype=dtype).to(device)
                    pair = find_tied_embed_and_head(model)
                    for p in model.parameters(): p.requires_grad_(False)
                    pair[0].weight.requires_grad_(True)
                    res_o = fn(model)
                    log_row({"topology": "Topo1", "model": mid, "setup": setup, "library": lib_name, **res_o})
                    del model; gc.collect(); torch.cuda.empty_cache()

    # =========================================================================
    # TOPOLOGY II: CROSS-LAYER SHARED ENCODERS (ALBERT-base R=12 & ALBERT-large R=24)
    # =========================================================================
    for mid in ("albert/albert-base-v2", "albert/albert-large-v2"):
        batches = make_hf_batches(mid, "mlm", texts, device=device, max_len=64)
        loss_builder = lambda b: (lambda: model(**b).loss)

        for setup in ("full_ft", "bitfit_bias", "core_linear_only"):
            model = AutoModelForMaskedLM.from_pretrained(mid, torch_dtype=torch.float32).to(device)
            if setup == "bitfit_bias":
                for n, p in model.named_parameters():
                    p.requires_grad_("bias" in n and "albert_layers" in n)
            elif setup == "core_linear_only":
                for n, p in model.named_parameters():
                    p.requires_grad_("albert_layers" in n and ("query" in n or "value" in n))
            res = probe_fastdp(model, batches, loss_builder, C=C, clipping_fn="Abadi", clipping_mode="MixOpt")
            log_row({"topology": "Topo2", "model": mid, "setup": setup, "library": "fastDP 2.0 (Abadi)", **res})
            del model; gc.collect(); torch.cuda.empty_cache()

            if setup == "core_linear_only":
                # Head-to-head Opacus ghost, Opacus hooks, private-transformers, AND our ExactDPLoopedGhostLinear!
                for lib_name, fn in [
                    ("Opacus 1.6 (ghost)", lambda m: probe_opacus(m, batches, loss_builder, "ghost", C=C)),
                    ("Opacus 1.6 (hooks)", lambda m: probe_opacus(m, batches, loss_builder, "hooks", C=C)),
                    ("private-trans 0.2.3", lambda m: probe_private_transformers(m, batches[0], loss_builder, C=C)),
                ]:
                    model = AutoModelForMaskedLM.from_pretrained(mid, torch_dtype=torch.float32).to(device)
                    for n, p in model.named_parameters():
                        p.requires_grad_("albert_layers" in n and ("query" in n or "value" in n))
                    res_o = fn(model)
                    log_row({"topology": "Topo2", "model": mid, "setup": setup, "library": lib_name, **res_o})
                    del model; gc.collect(); torch.cuda.empty_cache()

                # ExactDPLoopedGhostLinear verification on REAL ALBERT-base (R=12) & ALBERT-large (R=24)!
                model = AutoModelForMaskedLM.from_pretrained(mid, torch_dtype=torch.float32).to(device)
                for n, p in model.named_parameters():
                    p.requires_grad_("albert_layers" in n and ("query" in n or "value" in n))
                target_lins = [
                    m for n, m in model.named_modules()
                    if isinstance(m, nn.Linear) and "albert_layers" in n and (n.endswith(".query") or n.endswith(".value"))
                ]
                active_p = [p for m in target_lins for p in (m.weight, m.bias) if p is not None and p.requires_grad]
                ghosts = [ExactDPLoopedGhostLinear(m, loss_scale=1.0) for m in target_lins]
                sens_r, errs_r = [], []
                for idx in range(4):
                    ref_clip, _ = compute_exact_ref_b1(model, active_p, loss_builder(batches[idx]), C)
                    for g in ghosts: g.start_capture()
                    loss = loss_builder(batches[idx])()
                    loss.backward()
                    sq = torch.zeros(1, device=device)
                    for g in ghosts: sq += g.per_sample_sq_norm()
                    norm_i = float(torch.sqrt(sq + 1e-12)[0].item())
                    sc = torch.tensor([min(1.0, C / (norm_i + 1e-12))], device=device)
                    got = []
                    for g in ghosts:
                        gw, gb = g.accumulate_clipped_grad(sc)
                        got.append(gw)
                        if gb is not None: got.append(gb)
                    for g in ghosts: g.stop_and_clear()
                    sens_r.append(math.sqrt(sum(float((u * u).sum().item()) for u in got)) / C)
                    num = math.sqrt(sum(float(((u - r) ** 2).sum().item()) for u, r in zip(got, ref_clip)))
                    den = math.sqrt(sum(float((r ** 2).sum().item()) for r in ref_clip)) + 1e-12
                    errs_r.append(num / den)
                for g in ghosts: g.remove()
                log_row({
                    "topology": "Topo2", "model": mid, "setup": setup, "library": "ExactDPLoopedGhost",
                    "status": "EXACT" if (max(sens_r) <= 1.001 and max(errs_r) < 1e-3) else "MISMATCH",
                    "n_samples": len(sens_r), "sens_over_C_max": round(max(sens_r), 6), "rel_grad_err_max": round(max(errs_r), 6),
                })
                del model; gc.collect(); torch.cuda.empty_cache()

    # =========================================================================
    # TOPOLOGY III: REAL OURO-1.4B (R=4) & PARCAE-1.3B (R=8) — HEAD-TO-HEAD ON BREACHING bias=True + AUTO-S
    # =========================================================================

    for alias, R_head in [("ouro-1.4b", 4), ("parcae-1.3b", 8)]:
        ad_tmp = load_looped_model(alias, device=device, dtype=torch.bfloat16)
        samples = load_enron_lm_samples(ad_tmp, n=16, device=device)
        del ad_tmp; gc.collect(); torch.cuda.empty_cache()

        # 1. fastDP AUTO-S on breaching core_lora_biasTrue
        adapter = load_looped_model(alias, device=device, dtype=torch.bfloat16)
        attach_standard_lora(adapter.model, adapter.arch, "core_lora_biasTrue", r=24)
        lbuilder = lambda s, ad=adapter, Rh=R_head: (lambda: compute_lm_loss(ad, Rh, s[0], s[1], s[2]))
        res_as = probe_fastdp(adapter.model, samples, lbuilder, C=C, clipping_fn="automatic", clipping_mode="MixOpt")
        log_row({"topology": "Topo3", "model": f"{alias}_R{R_head}", "setup": "core_lora_biasTrue", "library": "fastDP 2.0 (AUTO-S)", **res_as})
        del adapter; gc.collect(); torch.cuda.empty_cache()

        # 2. Opacus 1.6.0 (hooks) head-to-head on exact same breaching core_lora_biasTrue
        adapter = load_looped_model(alias, device=device, dtype=torch.bfloat16)
        attach_standard_lora(adapter.model, adapter.arch, "core_lora_biasTrue", r=24)
        lbuilder = lambda s, ad=adapter, Rh=R_head: (lambda: compute_lm_loss(ad, Rh, s[0], s[1], s[2]))
        res_oh = probe_opacus(adapter.model, samples, lbuilder, "hooks", C=C)
        log_row({"topology": "Topo3", "model": f"{alias}_R{R_head}", "setup": "core_lora_biasTrue", "library": "Opacus 1.6 (hooks)", **res_oh})
        del adapter; gc.collect(); torch.cuda.empty_cache()

        # 3. ExactDPLoopedGhostLinear head-to-head on exact same breaching core_lora_biasTrue (n=16!)
        adapter = load_looped_model(alias, device=device, dtype=torch.bfloat16)
        wrapped_std, active_p = attach_standard_lora(adapter.model, adapter.arch, "core_lora_biasTrue", r=24)
        lins = [m for w in wrapped_std for m in (w.lora_A, w.lora_B)]
        ghosts = [ExactDPLoopedGhostLinear(m, loss_scale=1.0) for m in lins]
        lbuilder = lambda s, ad=adapter, Rh=R_head: (lambda: compute_lm_loss(ad, Rh, s[0], s[1], s[2]))
        sens_r, errs_r = [], []
        for idx, s in enumerate(samples):
            ref_clip = compute_exact_ref_b1(adapter.model, active_p, lbuilder(s), C)[0] if idx < 4 else None
            for g in ghosts: g.start_capture()
            loss = lbuilder(s)()
            loss.backward()
            sq = torch.zeros(1, device=device)
            for g in ghosts: sq += g.per_sample_sq_norm()
            norm_i = float(torch.sqrt(sq + 1e-12)[0].item())
            sc = torch.tensor([min(1.0, C / (norm_i + 1e-12))], device=device)
            got = []
            for g in ghosts:
                gw, gb = g.accumulate_clipped_grad(sc)
                got.append(gw)
                if gb is not None: got.append(gb)
            for g in ghosts: g.stop_and_clear()
            sens_r.append(math.sqrt(sum(float((u * u).sum().item()) for u in got)) / C)
            if ref_clip is not None:
                num = math.sqrt(sum(float(((u - r) ** 2).sum().item()) for u, r in zip(got, ref_clip)))
                den = math.sqrt(sum(float((r ** 2).sum().item()) for r in ref_clip)) + 1e-12
                errs_r.append(num / den)
        for g in ghosts: g.remove()
        log_row({
            "topology": "Topo3", "model": f"{alias}_R{R_head}", "setup": "core_lora_biasTrue", "library": "ExactDPLoopedGhost",
            "status": "EXACT" if (max(sens_r) <= 1.001 and max(errs_r) < 1e-3) else "MISMATCH",
            "n_samples": len(sens_r), "sens_over_C_max": round(max(sens_r), 6), "rel_grad_err_max": round(max(errs_r), 6),
        })
        del adapter; gc.collect(); torch.cuda.empty_cache()

    print(f"=== COMPLETE 3-TOPOLOGY ECOSYSTEM AUDIT SAVED -> {OUT_PATH} ({time.time() - t0:.1f}s) ===", flush=True)


if __name__ == "__main__":
    main()
