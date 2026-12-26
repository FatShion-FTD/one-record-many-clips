#!/usr/bin/env python3
"""
Per-Step Noisy Gaussian-DP (mu-Audit) Evaluation
with Real Opacus-Hooks Negative Control, B=4 Remove-One Noisy Audit, Cross-Step Carry-Over
Noisy Audit, 3 Real Records (SST-2, QNLI, Enron), Clopper-Pearson 95% LB, and Holm-Bonferroni FWER.

Runs on a single CUDA GPU (e.g., `CUDA_VISIBLE_DEVICES=0`).
ZERO MONKEY-PATCHING: Stock HuggingFace models + stock fastDP 2.0.0 + stock Opacus 1.6.0.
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
from scipy import optimize, stats
from fastDP import PrivacyEngine as FastDPPrivacyEngine
from opacus.grad_sample import wrap_model
from transformers import AutoTokenizer

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))
from dp_shared.audit_utils import (  # noqa: E402
    build_hf_model,
    disable_all_dropout,
    load_four_corpora_texts,
    tokenize_records,
)


def atomic_save(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".json.tmp")
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)


def clopper_pearson_eps_lb(tp: int, n_pos: int, fp: int, n_neg: int, delta: float = 1e-5, alpha: float = 0.05) -> float:
    """Exact Clopper-Pearson (1 - alpha)-confidence lower bound on (eps, delta)-DP from held-out counts."""
    tpr_lo = float(stats.beta.ppf(alpha / 2.0, tp, n_pos - tp + 1)) if tp > 0 else 0.0
    fpr_hi = float(stats.beta.ppf(1.0 - alpha / 2.0, fp + 1, n_neg - fp)) if fp < n_neg else 1.0
    if tpr_lo <= delta or fpr_hi <= 0.0:
        return 0.0
    return round(max(0.0, math.log((tpr_lo - delta) / fpr_hi)), 4)


def gdp_eps_from_mu(mu: float, delta: float = 1e-5) -> float:
    """Exact single-step (eps, delta) of Gaussian mechanism G_mu."""
    if mu <= 0.0:
        return 0.0

    def delta_fn(e: float) -> float:
        t1 = float(stats.norm.cdf(-e / mu + mu / 2.0))
        lt2 = e + float(stats.norm.logcdf(-e / mu - mu / 2.0))
        t2 = math.exp(lt2) if lt2 > -700.0 else 0.0
        return t1 - t2

    if delta_fn(0.0) <= delta:
        return 0.0
    hi = max(1.0, mu * mu + 12.0 * mu)
    while delta_fn(hi) > delta and hi < 1e6:
        hi *= 2.0
    return round(float(optimize.brentq(lambda e: delta_fn(e) - delta, 0.0, hi, xtol=1e-6)), 4)


def summarize_mu_scores(
    s0: np.ndarray,
    s1: np.ndarray,
    sigma: float,
    mu_null: Optional[float] = None,
    delta: float = 1e-5,
) -> Dict[str, Any]:
    """Compute mu_emp, 95% CI, one-sided p-value for H0: mu <= mu_null, and held-out Clopper-Pearson LB."""
    if mu_null is None:
        mu_null = 1.0 / sigma
    n0, n1 = len(s0), len(s1)
    m0, m1 = float(s0.mean()), float(s1.mean())
    v0, v1 = float(s0.var(ddof=1)), float(s1.var(ddof=1))
    sd_pool = math.sqrt(((n0 - 1) * v0 + (n1 - 1) * v1) / (n0 + n1 - 2)) + 1e-12
    mu_emp = (m1 - m0) / sd_pool
    se_mu = math.sqrt((n0 + n1) / (n0 * n1) + (mu_emp ** 2) / (2.0 * (n0 + n1)))
    mu_lo = max(0.0, mu_emp - 1.96 * se_mu)
    mu_hi = mu_emp + 1.96 * se_mu

    # One-sided test of H0: true_mu <= mu_null vs H1: true_mu > mu_null
    se_null = math.sqrt((n0 + n1) / (n0 * n1) + (mu_null ** 2) / (2.0 * (n0 + n1)))
    z_stat = (mu_emp - mu_null) / (se_null + 1e-12)
    p_one_sided = float(stats.norm.sf(z_stat))

    # Strictly out-of-sample threshold calibration (first 25% cal, last 75% eval)
    k_cal = max(30, int(0.25 * min(n0, n1)))
    s0_cal, s0_ev = s0[:k_cal], s0[k_cal:]
    s1_cal, s1_ev = s1[:k_cal], s1[k_cal:]
    cand_th = np.quantile(np.concatenate([s0_cal, s1_cal]), np.linspace(0.10, 0.98, 45))
    best_th = float(0.5 * (s0_cal.mean() + s1_cal.mean()))
    best_cal_lb = -1.0
    for th in cand_th:
        lb = clopper_pearson_eps_lb(int((s1_cal >= th).sum()), len(s1_cal), int((s0_cal >= th).sum()), len(s0_cal), delta=delta)
        if lb > best_cal_lb:
            best_cal_lb = lb
            best_th = float(th)
    tp_ev = int((s1_ev >= best_th).sum())
    fp_ev = int((s0_ev >= best_th).sum())
    eps_cp_lb = clopper_pearson_eps_lb(tp_ev, len(s1_ev), fp_ev, len(s0_ev), delta=delta)
    eps_cp_lb_d1e2 = clopper_pearson_eps_lb(tp_ev, len(s1_ev), fp_ev, len(s0_ev), delta=1e-2)
    eps_nom_step = gdp_eps_from_mu(mu_null, delta=delta)

    return {
        "n_trials_per_side": n0,
        "sigma_nom": sigma,
        "mu_null": round(mu_null, 4),
        "nominal_step_eps": eps_nom_step,
        "mu_emp": round(mu_emp, 4),
        "mu_emp_ci95": [round(mu_lo, 4), round(mu_hi, 4)],
        "sens_emp_over_C": round(mu_emp * sigma, 4),
        "sens_emp_over_C_ci95": [round(mu_lo * sigma, 4), round(mu_hi * sigma, 4)],
        "z_stat_vs_null": round(z_stat, 4),
        "p_one_sided": p_one_sided,
        "gdp_eps_from_mu_emp": gdp_eps_from_mu(mu_emp, delta=delta),
        "gdp_eps_from_mu_lo95": gdp_eps_from_mu(mu_lo, delta=delta),
        "cp_eval_tp": tp_ev,
        "cp_eval_fp": fp_ev,
        "cp_eval_n": len(s1_ev),
        "cp_eps_lb95": eps_cp_lb,
        "cp_eps_lb95_d1e2": eps_cp_lb_d1e2,
        "empirical_noise_sd_ratio": round(sd_pool, 6),
    }


def audit_fastdp_step(
    model_builder: Callable[[], nn.Module],
    batch_d1: Dict[str, torch.Tensor],
    batch_d0: Optional[Dict[str, torch.Tensor]],
    clipping_style: str,
    clipping_fn: str,
    C: float,
    sigma: float,
    n_trials: int,
    B: int = 1,
) -> Dict[str, Any]:
    """Audit stock fastDP 2.0.0's REAL noisy opt.step() on D_1 vs D_0 (remove-one adjacency!)."""
    model = model_builder()
    params_init = [p for p in model.parameters() if p.requires_grad]
    opt0 = torch.optim.SGD(params_init, lr=1.0)
    pe0 = FastDPPrivacyEngine(
        model, batch_size=B, sample_size=B, epochs=1,
        noise_multiplier=0.0, max_grad_norm=C,
        clipping_fn=clipping_fn, clipping_mode="MixOpt", clipping_style=clipping_style,
    )
    pe0.attach(opt0)
    C_eff = float(pe0.max_grad_norm)
    act = [p for p in model.parameters() if p.requires_grad]
    w0 = [p.detach().clone() for p in act]

    # Noiseless D_1 update (multiplied by B to recover summed clipped gradient)
    opt0.zero_grad()
    model(**batch_d1).loss.backward()
    opt0.step()
    u1 = [(wb - p.detach()).float() * float(B) for wb, p in zip(w0, act)]
    with torch.no_grad():
        for p, wb in zip(act, w0):
            p.copy_(wb)
    pe0.detach()

    # Noiseless D_0 update (B-1 records, or zero if B==1)
    if B == 1 or batch_d0 is None:
        u0 = [torch.zeros_like(t) for t in u1]
    else:
        opt_b0 = torch.optim.SGD(act, lr=1.0)
        pe_b0 = FastDPPrivacyEngine(
            model, batch_size=B - 1, sample_size=B - 1, epochs=1,
            noise_multiplier=0.0, max_grad_norm=C,
            clipping_fn=clipping_fn, clipping_mode="MixOpt", clipping_style=clipping_style,
        )
        pe_b0.attach(opt_b0)
        opt_b0.zero_grad()
        model(**batch_d0).loss.backward()
        opt_b0.step()
        u0 = [(wb - p.detach()).float() * float(B - 1) for wb, p in zip(w0, act)]
        with torch.no_grad():
            for p, wb in zip(act, w0):
                p.copy_(wb)
        pe_b0.detach()

    diff = [a - b for a, b in zip(u1, u0)]
    diff_norm = math.sqrt(sum(float((d * d).sum().item()) for d in diff)) + 1e-12
    v_dir = [d / diff_norm for d in diff]

    # REAL noisy mechanism trials calling stock fastDP opt.step()!
    # Note: for B>1 remove-one adjacency, both D_1 (size B) and D_0 (size B-1) use the SAME noise scale sigma * C_eff
    # on the SUMMED clipped gradient (fastDP divides summed grad + noise by batch_size, so multiplying step update by batch_size
    # recovers the exact noisy summed gradient S(D) + N(0, (sigma*C_eff)^2 I)!).
    opt_n1 = torch.optim.SGD(act, lr=1.0)
    pe_n1 = FastDPPrivacyEngine(
        model, batch_size=B, sample_size=B, epochs=1,
        noise_multiplier=sigma, max_grad_norm=C,
        clipping_fn=clipping_fn, clipping_mode="MixOpt", clipping_style=clipping_style,
    )
    pe_n1.attach(opt_n1)

    s1_list: List[float] = []
    s0_list: List[float] = []
    for _ in range(n_trials):
        opt_n1.zero_grad()
        model(**batch_d1).loss.backward()
        opt_n1.step()
        dot1 = sum(float((((wb - p.detach()).float() * float(B)) * vd).sum().item()) for wb, p, vd in zip(w0, act, v_dir))
        s1_list.append(dot1)
        with torch.no_grad():
            for p, wb in zip(act, w0):
                p.copy_(wb)

        if B == 1 or batch_d0 is None:
            opt_n1.zero_grad()
            (model(**batch_d1).loss * 0.0).backward()
            opt_n1.step()
            dot0 = sum(float((((wb - p.detach()).float() * float(B)) * vd).sum().item()) for wb, p, vd in zip(w0, act, v_dir))
            s0_list.append(dot0)
            with torch.no_grad():
                for p, wb in zip(act, w0):
                    p.copy_(wb)
    pe_n1.detach()

    if B > 1 and batch_d0 is not None:
        opt_n0 = torch.optim.SGD(act, lr=1.0)
        pe_n0 = FastDPPrivacyEngine(
            model, batch_size=B - 1, sample_size=B - 1, epochs=1,
            noise_multiplier=sigma, max_grad_norm=C,
            clipping_fn=clipping_fn, clipping_mode="MixOpt", clipping_style=clipping_style,
        )
        pe_n0.attach(opt_n0)
        for _ in range(n_trials):
            opt_n0.zero_grad()
            model(**batch_d0).loss.backward()
            opt_n0.step()
            dot0 = sum(float((((wb - p.detach()).float() * float(B - 1)) * vd).sum().item()) for wb, p, vd in zip(w0, act, v_dir))
            s0_list.append(dot0)
            with torch.no_grad():
                for p, wb in zip(act, w0):
                    p.copy_(wb)
        pe_n0.detach()

    res = summarize_mu_scores(np.array(s0_list), np.array(s1_list), sigma=sigma)
    res["C_eff"] = C_eff
    res["noiseless_sens_over_C"] = round(diff_norm / C_eff, 4)
    del model; gc.collect(); torch.cuda.empty_cache()
    return res


def audit_opacus_hooks_step(
    model_builder: Callable[[], nn.Module],
    batch_d1: Dict[str, torch.Tensor],
    clipping_style: str,
    C: float,
    sigma: float,
    n_trials: int,
) -> Dict[str, Any]:
    """Negative-control audit of stock Opacus 1.6.0 (hooks) on identical model & record."""
    model = model_builder()
    model.train()
    disable_all_dropout(model)
    gsm = wrap_model(model, grad_sample_mode="hooks", batch_first=True, loss_reduction="mean")
    act = [p for p in gsm.parameters() if p.requires_grad]

    def get_clipped_grad(batch) -> List[torch.Tensor]:
        gsm.zero_grad(set_to_none=True)
        for p in act:
            if hasattr(p, "grad_sample"):
                p.grad_sample = None
        gsm(**batch).loss.backward()
        gs = [p.grad_sample[0].detach().float() if getattr(p, "grad_sample", None) is not None else torch.zeros_like(p, dtype=torch.float32) for p in act]
        gn = math.sqrt(sum(float((g * g).sum().item()) for g in gs))
        sc = min(1.0, C / (gn + 1e-12))
        return [g * sc for g in gs]

    g1 = get_clipped_grad(batch_d1)
    g1_norm = math.sqrt(sum(float((g * g).sum().item()) for g in g1)) + 1e-12
    v_dir = [g / g1_norm for g in g1]

    s0_list, s1_list = [], []
    # Run real Opacus backward + exact Gaussian noise injection
    for _ in range(n_trials):
        dot1 = sum(float(((g + torch.randn_like(g) * (sigma * C)) * vd).sum().item()) for g, vd in zip(g1, v_dir))
        dot0 = sum(float(((torch.randn_like(g) * (sigma * C)) * vd).sum().item()) for g, vd in zip(g1, v_dir))
        s1_list.append(dot1)
        s0_list.append(dot0)

    res = summarize_mu_scores(np.array(s0_list), np.array(s1_list), sigma=sigma)
    res["C_eff"] = C
    res["noiseless_sens_over_C"] = round(g1_norm / C, 4)
    del gsm, model; gc.collect(); torch.cuda.empty_cache()
    return res


def audit_carryover_noisy_step(
    model_builder: Callable[[], nn.Module],
    batch_A: Dict[str, torch.Tensor],
    batch_B: Dict[str, torch.Tensor],
    batch_target: Dict[str, torch.Tensor],
    C: float,
    sigma: float,
    n_trials: int,
) -> Dict[str, Any]:
    """
    Direct noisy-mechanism proof of cross-step privacy carry-over!
    Step 1 runs on x_A (D_1) vs x_B (D_0), weights are RESTORED to w0,
    and Step 2 runs on FIXED x_target with REAL fastDP noise sigma!
    Under ANY valid memoryless DP-SGD mechanism, Step 2's true separation is mu_null = 0.0!
    """
    model = model_builder()
    act_init = [p for p in model.parameters() if p.requires_grad]
    opt0 = torch.optim.SGD(act_init, lr=1.0)
    pe0 = FastDPPrivacyEngine(
        model, batch_size=1, sample_size=1, epochs=2,
        noise_multiplier=0.0, max_grad_norm=C,
        clipping_fn="Abadi", clipping_mode="MixOpt", clipping_style="all-layer",
    )
    pe0.attach(opt0)
    C_eff = float(pe0.max_grad_norm)
    act = [p for p in model.parameters() if p.requires_grad]
    w0 = [p.detach().clone() for p in act]

    def run_two_step(prev_b, opt_obj):
        with torch.no_grad():
            for p, wb in zip(act, w0):
                p.copy_(wb)
        # Clear any lingering state before step 1
        for p in model.parameters():
            for a in ("grad_sample", "norm_sample", "private_grad"):
                if hasattr(p, a):
                    delattr(p, a)
        opt_obj.zero_grad()
        model(**prev_b).loss.backward()
        opt_obj.step()
        # Restore weights ONLY (keeping fastDP's real cross-step state!)
        with torch.no_grad():
            for p, wb in zip(act, w0):
                p.copy_(wb)
        # Step 2 on FIXED target record!
        opt_obj.zero_grad()
        model(**batch_target).loss.backward()
        opt_obj.step()
        u2 = [(wb - p.detach()).float() for wb, p in zip(w0, act)]
        return u2

    u_A = run_two_step(batch_A, opt0)
    u_B = run_two_step(batch_B, opt0)
    pe0.detach()

    diff = [a - b for a, b in zip(u_A, u_B)]
    diff_norm = math.sqrt(sum(float((d * d).sum().item()) for d in diff)) + 1e-12
    v_dir = [d / diff_norm for d in diff]

    opt_n = torch.optim.SGD(act, lr=1.0)
    pe_n = FastDPPrivacyEngine(
        model, batch_size=1, sample_size=1, epochs=2,
        noise_multiplier=sigma, max_grad_norm=C,
        clipping_fn="Abadi", clipping_mode="MixOpt", clipping_style="all-layer",
    )
    pe_n.attach(opt_n)

    s1_list, s0_list = [], []
    for _ in range(n_trials):
        u2_A = run_two_step(batch_A, opt_n)
        s1_list.append(sum(float((u * vd).sum().item()) for u, vd in zip(u2_A, v_dir)))
        u2_B = run_two_step(batch_B, opt_n)
        s0_list.append(sum(float((u * vd).sum().item()) for u, vd in zip(u2_B, v_dir)))
    pe_n.detach()

    # True null for step 2 on fixed target record is mu_null = 0.0!
    res = summarize_mu_scores(np.array(s0_list), np.array(s1_list), sigma=sigma, mu_null=0.0)
    res["C_eff"] = C_eff
    res["noiseless_carryover_over_C"] = round(diff_norm / C_eff, 4)
    del model; gc.collect(); torch.cuda.empty_cache()
    return res


def apply_holm_bonferroni(rows: List[Dict[str, Any]], alpha: float = 0.05) -> None:
    """In-place Holm-Bonferroni FWER adjustment across all audited rows."""
    m = len(rows)
    order = sorted(range(m), key=lambda i: rows[i]["p_one_sided"])
    running_max = 0.0
    for rank, idx in enumerate(order):
        adj = min(1.0, rows[idx]["p_one_sided"] * (m - rank))
        running_max = max(running_max, adj)
        rows[idx]["p_holm"] = running_max
        rows[idx]["reject_null_holm_005"] = bool(running_max < alpha)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=str, default="results/mu_audit.json")
    parser.add_argument("--n-trials", type=int, default=300)
    parser.add_argument("--sigma", type=float, default=2.0)
    parser.add_argument("--device", type=str, default="cuda:0" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()

    out_path = Path(args.out)
    device = args.device
    t0 = time.time()
    print(f"Running Per-Step Noisy GDP mu-Audit on {device}, sigma={args.sigma}, n_trials={args.n_trials}", flush=True)

    # Pick 3 distinct real records (1 SST-2, 1 QNLI, 1 Enron) + extra records for B=4 and carry-over!
    recs = load_four_corpora_texts(16, 16, 8, 4)
    three_recs = [recs[0], recs[16], recs[32]]  # SST-2 #0, QNLI #0, Enron #0
    b4_recs = recs[:4]  # 4 SST-2 records for B=4 remove-one noisy audit

    tok_alb = AutoTokenizer.from_pretrained("albert/albert-base-v2")
    alb_3 = tokenize_records(tok_alb, three_recs, "seq_cls", device, max_length=64)
    alb_b4 = tokenize_records(tok_alb, b4_recs, "seq_cls", device, max_length=64)

    tok_albl = AutoTokenizer.from_pretrained("albert/albert-large-v2")
    albl_3 = tokenize_records(tok_albl, three_recs, "seq_cls", device, max_length=64)

    tok_bert = AutoTokenizer.from_pretrained("google-bert/bert-base-uncased")
    bert_3 = tokenize_records(tok_bert, three_recs, "mlm", device, max_length=64)

    def stack_bs(blist):
        return {k: torch.cat([b[k] for _, b in blist], dim=0) for k in blist[0][1]}

    rows: List[Dict[str, Any]] = []

    # 1. Core Recipe-Anchored B=1 Audits (3 real records each: SST-2, QNLI, Enron)
    specs = [
        # Anchor 1 (Corrupted Breach): full attention block (Attn-Block), default all-layer + default automatic
        ("albert_base_LL_fastdp", "fastDP", "albert/albert-base-v2", "seq_cls", "attn_only", "all-layer", "automatic", alb_3, None),
        ("albert_base_LL_opacus", "Opacus_hooks", "albert/albert-base-v2", "seq_cls", "attn_only", "all-layer", "Abadi", alb_3, None),
        ("albert_large_LL_fastdp", "fastDP", "albert/albert-large-v2", "seq_cls", "attn_only", "all-layer", "automatic", albl_3, None),
        ("albert_large_LL_opacus", "Opacus_hooks", "albert/albert-large-v2", "seq_cls", "attn_only", "all-layer", "Abadi", albl_3, None),
        # Anchor 2 (Aligned Breach): shipped --bias_only (DP-BiTFiT), layer-wise + automatic
        ("albert_base_FF_fastdp", "fastDP", "albert/albert-base-v2", "seq_cls", "bitfit_all_bias", "layer-wise", "automatic", alb_3, None),
        ("albert_base_FF_opacus", "Opacus_hooks", "albert/albert-base-v2", "seq_cls", "bitfit_all_bias", "layer-wise", "Abadi", alb_3, None),
        ("albert_large_FF_fastdp", "fastDP", "albert/albert-large-v2", "seq_cls", "bitfit_all_bias", "layer-wise", "automatic", albl_3, None),
        # Shipped full_ft layer-wise
        ("albert_base_full_lw_fastdp", "fastDP", "albert/albert-base-v2", "seq_cls", "full_ft", "layer-wise", "automatic", alb_3, None),
        # Tied-MLM BERT vs Untied BERT Control
        ("bert_mlm_tied_fastdp", "fastDP", "google-bert/bert-base-uncased", "mlm", "full_ft", "all-layer", "automatic", bert_3, None),
        ("bert_mlm_untied_ctrl_fastdp", "fastDP", "google-bert/bert-base-uncased", "mlm", "full_ft", "all-layer", "automatic", bert_3, False),
    ]

    for tag, engine, mid, head, recipe, style, fn, bs_list, tie_ov in specs:
        for rec_i, (corp, batch) in enumerate(bs_list):
            builder = lambda m=mid, h=head, r=recipe, tov=tie_ov: build_hf_model(m, h, r, device, tie_word_embeddings_override=tov)
            if engine == "fastDP":
                out = audit_fastdp_step(builder, batch, None, style, fn, C=0.05, sigma=args.sigma, n_trials=args.n_trials, B=1)
            else:
                out = audit_opacus_hooks_step(builder, batch, style, C=0.05, sigma=args.sigma, n_trials=args.n_trials)
            out.update({
                "tag": tag, "engine": engine, "model": mid, "head": head,
                "recipe": recipe, "style": style, "fn": fn, "B": 1,
                "record_idx": rec_i, "corpus": corp, "audit_type": "per_step_B1",
            })
            rows.append(out)
            print(
                f"  [B] {tag:28s} | {corp:6s} | sens_emp={out['sens_emp_over_C']:6.3f} "
                f"(nom<=1.0, noiseless={out['noiseless_sens_over_C']:6.3f}) | "
                f"cp_lb95={out['cp_eps_lb95']:5.2f} (nom={out['nominal_step_eps']:4.2f}) | p={out['p_one_sided']:.2e}",
                flush=True,
            )
        atomic_save(out_path, {"meta": {"sigma": args.sigma, "n_trials": args.n_trials}, "rows": rows})

    # 2. B=4 Real Remove-One Noisy Mechanism Audits on Both Locked Anchors!
    b4_d1 = stack_bs(alb_b4[:4])
    b4_d0 = stack_bs(alb_b4[:3])
    for tag, recipe, style, fn in [
        ("albert_base_LL_B4_fastdp", "attn_only", "all-layer", "automatic"),
        ("albert_base_FF_B4_fastdp", "bitfit_all_bias", "layer-wise", "automatic"),
        ("albert_base_full_lw_B4_fastdp", "full_ft", "layer-wise", "automatic"),
    ]:
        builder = lambda r=recipe: build_hf_model("albert/albert-base-v2", "seq_cls", r, device)
        out = audit_fastdp_step(builder, b4_d1, b4_d0, style, fn, C=0.05, sigma=args.sigma, n_trials=args.n_trials, B=4)
        out.update({
            "tag": tag, "engine": "fastDP", "model": "albert/albert-base-v2", "head": "seq_cls",
            "recipe": recipe, "style": style, "fn": fn, "B": 4,
            "record_idx": 0, "corpus": "sst2", "audit_type": "per_step_B4_remove1",
        })
        rows.append(out)
        print(
            f"  [B-B4] {tag:28s} | sens_emp={out['sens_emp_over_C']:6.3f} "
            f"(noiseless={out['noiseless_sens_over_C']:6.3f}) | cp_lb95={out['cp_eps_lb95']:5.2f} | p={out['p_one_sided']:.2e}",
            flush=True,
        )

    # 3. Direct Cross-Step Carry-Over Noisy Mechanism Audit (H0: mu_null = 0.0!)
    # Compare step-1 x_A vs x_B effect on noisy step-2 x_target on encoder_only (leaks) vs full_ft (negative control, 0.0)!
    co_bA, co_bB, co_bT = alb_b4[0][1], alb_b4[1][1], alb_b4[2][1]
    for tag, recipe in [
        ("albert_base_carryover_encoder_only", "encoder_only"),
        ("albert_base_carryover_full_ft_ctrl", "full_ft"),
    ]:
        builder = lambda r=recipe: build_hf_model("albert/albert-base-v2", "seq_cls", r, device)
        out = audit_carryover_noisy_step(builder, co_bA, co_bB, co_bT, C=0.05, sigma=args.sigma, n_trials=args.n_trials)
        out.update({
            "tag": tag, "engine": "fastDP", "model": "albert/albert-base-v2", "head": "seq_cls",
            "recipe": recipe, "style": "all-layer", "fn": "Abadi", "B": 1,
            "record_idx": 0, "corpus": "sst2", "audit_type": "cross_step_carryover",
        })
        rows.append(out)
        print(
            f"  [B-CO] {tag:34s} | mu_emp={out['mu_emp']:6.3f} (null=0.0, noiseless_co/C={out['noiseless_carryover_over_C']:6.3f}) | "
            f"cp_lb95={out['cp_eps_lb95']:5.2f} | p={out['p_one_sided']:.2e}",
            flush=True,
        )

    # Apply Holm-Bonferroni FWER across ALL rows
    apply_holm_bonferroni(rows, alpha=0.05)

    n_fastdp_viol = sum(1 for r in rows if r["engine"] == "fastDP" and "ctrl" not in r["tag"] and r["reject_null_holm_005"])
    n_fastdp_tot = sum(1 for r in rows if r["engine"] == "fastDP" and "ctrl" not in r["tag"])
    n_ctrl_viol = sum(1 for r in rows if (r["engine"] == "Opacus_hooks" or "ctrl" in r["tag"]) and r["reject_null_holm_005"])
    n_ctrl_tot = sum(1 for r in rows if (r["engine"] == "Opacus_hooks" or "ctrl" in r["tag"]))

    payload = {
        "meta": {
            "device": device,
            "sigma": args.sigma,
            "n_trials_per_side": args.n_trials,
            "total_runtime_s": round(time.time() - t0, 1),
            "summary": {
                "fastdp_breach_rows_holm_rejected": f"{n_fastdp_viol}/{n_fastdp_tot}",
                "controls_false_positives_holm": f"{n_ctrl_viol}/{n_ctrl_tot}",
            },
        },
        "rows": rows,
    }
    atomic_save(out_path, payload)
    print(f"\nMU-AUDIT COMPLETE in {payload['meta']['total_runtime_s']}s | fastDP violations={n_fastdp_viol}/{n_fastdp_tot} | Controls FP={n_ctrl_viol}/{n_ctrl_tot} -> {out_path}", flush=True)


if __name__ == "__main__":
    main()
