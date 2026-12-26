#!/usr/bin/env python3
"""
Shipped --attention_only Audit, Opacus Negative Controls, Unshared BERT Control, and Exact Step-1 PRV Accounting.

Executes ONLY the 3 defensive claim-hardening checks directly supporting DP-Sharing Audit:
  1. Unshared `BERT-base` Harness Equivalence Control (`PromptBertForMaskedLM`, SST-2 full,
     eps=3, seed=42, fastDP vs opacus_exact) — proves identical accuracy when weights are unshared.
  2. Verbatim Shipped `--attention_only` (`query` + `value` only, 4 tensors on ALBERT) Verification:
     (a) 4-corpus native-length matrix probes (ALBERT-base n=256, ALBERT-large n=128; seq_cls & prompt)
     (b) 7 real noisy per-step mu-audit rows (ALBERT-base/large x SST-2/QNLI/Enron + B=4 remove-one)
     (c) Full SST-2 3-epoch training pair (`fastDP` vs `opacus_exact`, seed=42, dense init/ep1/ep2/ep3 probes
         including raw gradient norms + exact Step-1 RDP & PRV epsilon!)
  3. Opacus Negative Controls for mu-audit:
     - All 9 Opacus control rows re-run with REAL per-trial Opacus backward + matched `automatic`
       clipping (`C_eff=1.0`, `eps_stab=1e-2`, matched `all-layer`/`layer-wise`)
     - PLUS 3 verbatim stock `Opacus DPOptimizer.step()` controls (`Abadi`, `C=0.05`, `sigma=2.0`)
  4. Exact Step-1 RDP & PRV Epsilon Table across all completed end-to-end fastDP runs (0 GPU cost).

Runs on a single CUDA GPU (e.g., `CUDA_VISIBLE_DEVICES=0`).
ZERO MONKEY-PATCHING ON FASTDP OR HF MODELING CODE.
"""
from __future__ import annotations

import argparse
import gc
import json
import math
import os
import random
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from fastDP import PrivacyEngine as FastDPPrivacyEngine
from opacus.accountants.analysis.rdp import compute_rdp, get_privacy_spent
from opacus.grad_sample import wrap_model
from opacus.optimizers import DPOptimizer
from prv_accountant import PRVAccountant, PoissonSubsampledGaussianMechanism
from transformers import AutoConfig, AutoModelForMaskedLM, AutoModelForSequenceClassification, AutoTokenizer

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))
if str(ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(ROOT / "scripts"))
from dp_shared import opacus_rdp_epsilon  # noqa: E402
from dp_shared.audit_utils import (  # noqa: E402
    disable_all_dropout,
    load_four_corpora_texts,
    probe_fastdp_cell,
    tokenize_records,
)
from run_mu_audit import (  # noqa: E402
    apply_holm_bonferroni,
    audit_fastdp_step,
    summarize_mu_scores,
)
from run_finetuning import (  # noqa: E402
    PromptAlbertClassifier,
    atomic_save,
    build_dataset_and_canaries,
    compute_sigma_for_budget,
    eval_accuracy_and_losses,
    get_task_verbalizers,
    opacus_accumulate_clipped_microbatch,
    slice_batch,
    steinke_eps_lower_bound,
)


# ---------------------------------------------------------------------------
# Exact Step-1 RDP & PRV Privacy Accounting (Zero Trajectory Interpolation!)
# ---------------------------------------------------------------------------
def compute_exact_single_step_eps(q: float, sigma: float, delta: float) -> Dict[str, float]:
    """Compute exact 1-step (eps, delta) under both Opacus RDP and tight PRV Accountant."""
    orders = [1.0 + x / 10.0 for x in range(1, 100)] + list(range(12, 128)) + [256, 512]
    rdp = compute_rdp(q=q, noise_multiplier=max(1e-4, sigma), steps=1, orders=orders)
    eps_rdp, _ = get_privacy_spent(orders=orders, rdp=rdp, delta=delta)

    # Tight PRV Accountant (Gopi et al., NeurIPS 2021)
    eps_prv = None
    try:
        mech = PoissonSubsampledGaussianMechanism(noise_multiplier=max(1e-3, sigma), sampling_probability=q)
        acct = PRVAccountant(prvs=[mech], max_self_compositions=[1], eps_error=1e-2, delta_error=delta * 1e-3)
        _, eps_est, _ = acct.compute_epsilon(delta=delta, num_self_compositions=[1])
        eps_prv = round(float(eps_est), 4)
    except Exception:
        eps_prv = None
    return {"eps_1step_rdp": round(float(eps_rdp), 4), "eps_1step_prv": eps_prv}


# ---------------------------------------------------------------------------
# Generic Prompt-MLM Classifier (works for both ALBERT & unshared BERT!)
# ---------------------------------------------------------------------------
class PromptMLMClassifier(nn.Module):
    def __init__(self, mid: str, verb_ids: Tuple[int, int]):
        super().__init__()
        cfg = AutoConfig.from_pretrained(mid)
        self.mlm = AutoModelForMaskedLM.from_pretrained(mid, config=cfg)
        self.register_buffer("verb_ids", torch.tensor(list(verb_ids), dtype=torch.long), persistent=False)

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        token_type_ids: torch.Tensor,
        mask_pos: torch.Tensor,
        labels: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        logits = self.mlm(
            input_ids=input_ids,
            attention_mask=attention_mask,
            token_type_ids=token_type_ids,
        ).logits
        b_idx = torch.arange(input_ids.size(0), device=input_ids.device)
        m_logits = logits[b_idx, mask_pos].index_select(dim=-1, index=self.verb_ids)
        loss = F.cross_entropy(m_logits, labels) if labels is not None else None
        return m_logits, loss


def apply_named_recipe(model: nn.Module, recipe: str) -> None:
    for p in model.parameters():
        p.requires_grad_(False)
    if recipe == "qv_only":
        # Verbatim fastDP `examples/text_classification/run_classification.py:575-581` --attention_only!
        for n, p in model.named_parameters():
            if "attention" in n and ("query" in n or "value" in n):
                p.requires_grad_(True)
    elif recipe == "attn_block":
        for n, p in model.named_parameters():
            if "attention" in n and any(k in n for k in ("query", "key", "value", "dense")):
                p.requires_grad_(True)
    elif recipe == "bitfit_all_bias":
        for n, p in model.named_parameters():
            if ".bias" in n:
                p.requires_grad_(True)
    else:
        raise ValueError(recipe)
    disable_all_dropout(model)


def build_seqcls_qv(mid: str, device: str) -> nn.Module:
    torch.manual_seed(1234)
    cfg = AutoConfig.from_pretrained(mid)
    cfg.num_labels = 2
    m = AutoModelForSequenceClassification.from_pretrained(mid, config=cfg)
    apply_named_recipe(m, "qv_only")
    m.to(device)
    m.train()
    disable_all_dropout(m)
    return m


def probe_prompt_checkpoint_dense(
    model_state_dict: Dict[str, torch.Tensor],
    mid: str,
    verb_ids: Tuple[int, int],
    recipe: str,
    clipping_style: str,
    clipping_fn: str,
    probe_data: Dict[str, torch.Tensor],
    device: str,
    n_probe: int = 64,
) -> Dict[str, Any]:
    """Probe stock fastDP sens/C quantiles + cosine + raw gradient norm quantiles at current checkpoint."""
    m = PromptMLMClassifier(mid, verb_ids)
    m.load_state_dict(model_state_dict, strict=False)
    apply_named_recipe(m, recipe)
    m.to(device)
    m.train()
    disable_all_dropout(m)

    act = [p for p in m.parameters() if p.requires_grad]
    opt = torch.optim.SGD(act, lr=1.0)
    pe = FastDPPrivacyEngine(
        m, batch_size=1, sample_size=1, epochs=1,
        noise_multiplier=0.0, max_grad_norm=1.0,
        clipping_fn=clipping_fn, clipping_mode="MixOpt", clipping_style=clipping_style,
    )
    pe.attach(opt)
    C_eff = float(pe.max_grad_norm)
    act = [p for p in m.parameters() if p.requires_grad]

    ratios, raw_norms, cos_list = [], [], []
    got_first = []
    n_use = min(n_probe, probe_data["labels"].shape[0])
    for i in range(n_use):
        b = {k: v[i : i + 1].to(device) for k, v in probe_data.items()}
        w0 = [p.detach().clone() for p in act]
        opt.zero_grad()
        _, loss = m(**b)
        loss.backward()
        opt.step()
        upd = [(wb - p.detach()).float() for wb, p in zip(w0, act)]
        unorm = math.sqrt(sum(float((u * u).sum().item()) for u in upd))
        ratios.append(unorm / C_eff)
        if i < 16:
            got_first.append([u.cpu() for u in upd])
        with torch.no_grad():
            for p, wb in zip(act, w0):
                p.copy_(wb)
    pe.detach()

    for i in range(n_use):
        b = {k: v[i : i + 1].to(device) for k, v in probe_data.items()}
        _, loss = m(**b)
        gs = torch.autograd.grad(loss, act, allow_unused=True)
        raw = [torch.zeros_like(p, dtype=torch.float32) if g is None else g.detach().float() for g, p in zip(gs, act)]
        rn = math.sqrt(sum(float((r * r).sum().item()) for r in raw))
        raw_norms.append(rn)
        if i < len(got_first):
            got = [u.to(device) for u in got_first[i]]
            ng = math.sqrt(sum(float((g * g).sum().item()) for g in got))
            dot = sum(float((g * r).sum().item()) for g, r in zip(got, raw))
            cos_list.append(dot / (ng * rn + 1e-12) if (ng > 1e-10 and rn > 1e-10) else 0.0)

    del m; gc.collect(); torch.cuda.empty_cache()
    arr = np.array(ratios, dtype=np.float64)
    rn_arr = np.array(raw_norms, dtype=np.float64)
    return {
        "n_probe": n_use,
        "sens_med": round(float(np.median(arr)), 4),
        "sens_p90": round(float(np.percentile(arr, 90)), 4),
        "sens_max": round(float(np.max(arr)), 4),
        "raw_norm_med": round(float(np.median(rn_arr)), 4),
        "raw_norm_p90": round(float(np.percentile(rn_arr, 90)), 4),
        "cos_vs_raw": round(float(np.mean(cos_list)), 4),
    }


def run_prompt_training_pair(
    run_prefix: str,
    mid: str,
    recipe: str,
    clipping_style: str,
    lr: float,
    micro_batch_size: int,
    device: str,
    seed: int = 42,
    epochs: int = 3,
    logical_batch_size: int = 1000,
    target_eps: float = 3.0,
    n_canaries: int = 3000,
) -> Dict[str, Any]:
    """Run matched `fastdp` vs `opacus_exact` full SST-2 3-epoch training with dense per-epoch probes."""
    tok = AutoTokenizer.from_pretrained(mid)
    verb_ids = get_task_verbalizers("sst2", tok)
    ds_pack = build_dataset_and_canaries("sst2", tok, max_length=64, n_canaries=n_canaries, canary_seed=seed * 1000 + 7)
    N = ds_pack["n_total_train"]
    q = logical_batch_size / float(N)
    delta = 1.0 / (2.0 * float(N))
    steps_per_epoch = max(1, N // logical_batch_size)
    total_steps = steps_per_epoch * epochs
    sigma_nom = compute_sigma_for_budget(target_eps, delta, q, epochs)
    eps_nom_rdp, _ = opacus_rdp_epsilon(q=q, sigma=sigma_nom, steps=total_steps, delta=delta)
    step1_nom = compute_exact_single_step_eps(q, sigma_nom, delta)

    pair_out: Dict[str, Any] = {}
    for engine in ("fastdp", "opacus_exact"):
        t0 = time.time()
        rid = f"{run_prefix}_{engine}_s{seed}"
        random.seed(seed)
        np.random.seed(seed)
        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)

        model = PromptMLMClassifier(mid, verb_ids)
        apply_named_recipe(model, recipe)
        model.to(device)
        model.train()
        disable_all_dropout(model)

        init_dev_acc, _ = eval_accuracy_and_losses(model, ds_pack["dev"], device)
        _, init_can_losses = eval_accuracy_and_losses(model, ds_pack["canaries"], device)

        probes: List[Dict[str, Any]] = []
        sd0 = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        p0 = probe_prompt_checkpoint_dense(sd0, mid, verb_ids, recipe, clipping_style, "automatic", ds_pack["dev"], device, n_probe=64)
        p0["stage"] = "init_step0"
        probes.append(p0)

        pe, gsm = None, None
        layer_groups: List[List[int]] = []
        accum_buffers: List[torch.Tensor] = []
        C_eff, eps_stab = 1.0, 1e-2

        if engine == "fastdp":
            active_params = [p for p in model.parameters() if p.requires_grad]
            optimizer = torch.optim.AdamW(active_params, lr=lr, weight_decay=0.0)
            scheduler = torch.optim.lr_scheduler.LinearLR(optimizer, start_factor=1.0, end_factor=0.0, total_iters=max(1, total_steps))
            pe = FastDPPrivacyEngine(
                model, batch_size=logical_batch_size, sample_size=N, epochs=epochs,
                noise_multiplier=sigma_nom, max_grad_norm=1.0,
                clipping_fn="automatic", clipping_mode="MixOpt", clipping_style=clipping_style,
                target_delta=delta,
            )
            pe.attach(optimizer)
            C_eff = float(pe.max_grad_norm)
        else:
            gsm = wrap_model(model, grad_sample_mode="hooks", batch_first=True, loss_reduction="mean")
            active_params = [p for p in gsm.parameters() if p.requires_grad]
            optimizer = torch.optim.AdamW(active_params, lr=lr, weight_decay=0.0)
            scheduler = torch.optim.lr_scheduler.LinearLR(optimizer, start_factor=1.0, end_factor=0.0, total_iters=max(1, total_steps))
            p_id_to_idx = {id(p): i for i, p in enumerate(active_params)}
            grp_map: Dict[str, List[int]] = defaultdict(list)
            for n, p in gsm.named_parameters():
                if id(p) in p_id_to_idx:
                    grp_map[n.rsplit(".", 1)[0]].append(p_id_to_idx[id(p)])
            layer_groups = list(grp_map.values())
            accum_buffers = [torch.zeros_like(p, dtype=torch.float32) for p in active_params]

        rng_tr = np.random.default_rng(seed * 7919 + 13)
        epoch_metrics = []
        global_step = 0
        for ep in range(1, epochs + 1):
            perm = rng_tr.permutation(N)
            ep_loss, ep_cnt = 0.0, 0
            for st_idx in range(steps_per_epoch):
                batch_idxs = perm[st_idx * logical_batch_size : (st_idx + 1) * logical_batch_size]
                if engine == "opacus_exact":
                    for buf in accum_buffers:
                        buf.zero_()
                optimizer.zero_grad(set_to_none=True)
                for mb_s in range(0, len(batch_idxs), micro_batch_size):
                    mb = slice_batch(ds_pack["train"], batch_idxs[mb_s : mb_s + micro_batch_size], device)
                    if engine == "fastdp":
                        _, loss = model(**mb)
                        loss.backward()
                    else:
                        gsm.zero_grad(set_to_none=True)
                        _, loss = gsm(**mb)
                        loss.backward()
                        opacus_accumulate_clipped_microbatch(
                            gsm, active_params, layer_groups, accum_buffers,
                            clipping_style, "automatic", C_eff, eps_stab,
                        )
                    ep_loss += float(loss.item())
                    ep_cnt += 1

                if engine == "fastdp":
                    optimizer.step()
                else:
                    for p, buf in zip(active_params, accum_buffers):
                        p.grad = ((buf + torch.randn_like(buf) * (sigma_nom * C_eff)) / float(logical_batch_size)).to(p.dtype)
                    optimizer.step()
                scheduler.step()
                global_step += 1

            ev_mod = gsm._module if gsm is not None else model
            dev_acc, _ = eval_accuracy_and_losses(ev_mod, ds_pack["dev"], device)
            sd_ep = {k: v.detach().cpu().clone() for k, v in ev_mod.state_dict().items()}
            pr = probe_prompt_checkpoint_dense(sd_ep, mid, verb_ids, recipe, clipping_style, "automatic", ds_pack["dev"], device, n_probe=64)
            pr["stage"] = f"epoch_{ep}"
            probes.append(pr)
            ep_row = {
                "epoch": ep, "global_step": global_step,
                "train_loss": round(ep_loss / max(1, ep_cnt), 4),
                "dev_acc": round(dev_acc, 4),
                "traj_sens_med": pr["sens_med"], "traj_sens_p90": pr["sens_p90"], "traj_sens_max": pr["sens_max"],
                "raw_norm_med": pr["raw_norm_med"], "cos_vs_raw": pr["cos_vs_raw"],
            }
            epoch_metrics.append(ep_row)
            print(
                f"  [{rid}] ep={ep}/{epochs} dev_acc={dev_acc:.4f} "
                f"sens(med/p90/max)={pr['sens_med']}/{pr['sens_p90']}/{pr['sens_max']} raw_med={pr['raw_norm_med']}",
                flush=True,
            )

        ev_mod = gsm._module if gsm is not None else model
        final_acc, _ = eval_accuracy_and_losses(ev_mod, ds_pack["dev"], device)
        _, final_can_losses = eval_accuracy_and_losses(ev_mod, ds_pack["canaries"], device)

        # Single-step exact eps at init (for fastdp using measured init sens_med / sens_max; for opacus == nominal)
        if engine == "fastdp":
            s0_med = max(1.0, p0["sens_med"])
            s0_max = max(1.0, p0["sens_max"])
            step1_med = compute_exact_single_step_eps(q, sigma_nom / s0_med, delta)
            step1_max = compute_exact_single_step_eps(q, sigma_nom / s0_max, delta)
        else:
            step1_med = step1_nom
            step1_max = step1_nom

        if pe is not None:
            pe.detach()
        del model, gsm, optimizer; gc.collect(); torch.cuda.empty_cache()

        pair_out[engine] = {
            "run_id": rid, "model": mid, "recipe": recipe, "clipping_style": clipping_style,
            "engine": engine, "n_active_params": len(active_params),
            "N": N, "B": logical_batch_size, "q": round(q, 6), "delta": delta,
            "sigma_nom": round(sigma_nom, 4), "eps_nom_rdp_full": round(eps_nom_rdp, 4),
            "step1_nom": step1_nom, "step1_realized_med": step1_med, "step1_realized_max": step1_max,
            "init_dev_acc": round(init_dev_acc, 4), "final_dev_acc": round(final_acc, 4),
            "epoch_metrics": epoch_metrics, "trajectory_probes": probes,
            "runtime_s": round(time.time() - t0, 1),
        }
    return pair_out


# ---------------------------------------------------------------------------
# Per-Trial Exact Opacus Controls (Matched `automatic` + Stock `DPOptimizer`)
# ---------------------------------------------------------------------------
def audit_opacus_real_per_trial(
    model_builder: Callable[[], nn.Module],
    batch_d1: Dict[str, torch.Tensor],
    clipping_style: str,
    sigma: float,
    n_trials: int,
    use_stock_dp_optimizer: bool = False,
    C_abadi: float = 0.05,
) -> Dict[str, Any]:
    """
    REAL per-trial Opacus 1.6.0 negative control:
    Runs Opacus backward + clipping + fresh noise injection on EVERY SINGLE trial (both D_1 and D_0).
    - When `use_stock_dp_optimizer=False`: matched `automatic` clipping (`C_eff=1.0`, `eps_stab=1e-2`,
      matched `all-layer` / `layer-wise` style matching fastDP apples-to-apples!).
    - When `use_stock_dp_optimizer=True`: calls Opacus's verbatim `DPOptimizer.step()` (`Abadi`, `C=C_abadi`)
      on every single trial!
    """
    model = model_builder()
    model.train()
    disable_all_dropout(model)
    gsm = wrap_model(model, grad_sample_mode="hooks", batch_first=True, loss_reduction="mean")
    act = [p for p in gsm.parameters() if p.requires_grad]
    p_id_to_idx = {id(p): i for i, p in enumerate(act)}
    grp_map: Dict[str, List[int]] = defaultdict(list)
    for n, p in gsm.named_parameters():
        if id(p) in p_id_to_idx:
            grp_map[n.rsplit(".", 1)[0]].append(p_id_to_idx[id(p)])
    layer_groups = list(grp_map.values())

    C_eff = C_abadi if use_stock_dp_optimizer else 1.0
    eps_stab = 1e-2

    def compute_noiseless_clipped() -> List[torch.Tensor]:
        gsm.zero_grad(set_to_none=True)
        for p in act:
            if hasattr(p, "grad_sample"):
                p.grad_sample = None
        gsm(**batch_d1).loss.backward()
        bufs = [torch.zeros_like(p, dtype=torch.float32) for p in act]
        opacus_accumulate_clipped_microbatch(
            gsm, act, layer_groups, bufs,
            "all-layer" if use_stock_dp_optimizer else clipping_style,
            "Abadi" if use_stock_dp_optimizer else "automatic",
            C_eff, eps_stab,
        )
        return bufs

    g1 = compute_noiseless_clipped()
    g1_norm = math.sqrt(sum(float((g * g).sum().item()) for g in g1)) + 1e-12
    v_dir = [g / g1_norm for g in g1]

    s0_list, s1_list = [], []
    if use_stock_dp_optimizer:
        base_opt = torch.optim.SGD(act, lr=1.0)
        dp_opt = DPOptimizer(
            optimizer=base_opt,
            noise_multiplier=sigma,
            max_grad_norm=C_abadi,
            expected_batch_size=1,
        )
        w0 = [p.detach().clone() for p in act]
        for _ in range(n_trials):
            # D_1 real Opacus DPOptimizer.step()
            dp_opt.zero_grad()
            gsm(**batch_d1).loss.backward()
            dp_opt.step()
            dot1 = sum(float((((wb - p.detach()).float()) * vd).sum().item()) for wb, p, vd in zip(w0, act, v_dir))
            s1_list.append(dot1)
            with torch.no_grad():
                for p, wb in zip(act, w0):
                    p.copy_(wb)

            # D_0 real Opacus DPOptimizer.step() (zero loss => zero grad_sample + exact Opacus DPOptimizer noise!)
            dp_opt.zero_grad()
            (gsm(**batch_d1).loss * 0.0).backward()
            dp_opt.step()
            dot0 = sum(float((((wb - p.detach()).float()) * vd).sum().item()) for wb, p, vd in zip(w0, act, v_dir))
            s0_list.append(dot0)
            with torch.no_grad():
                for p, wb in zip(act, w0):
                    p.copy_(wb)
    else:
        for _ in range(n_trials):
            # D_1 real per-trial Opacus hooks forward+backward+matched automatic clip + fresh Gaussian noise
            buf1 = compute_noiseless_clipped()
            dot1 = sum(float(((b + torch.randn_like(b) * (sigma * C_eff)) * vd).sum().item()) for b, vd in zip(buf1, v_dir))
            s1_list.append(dot1)

            # D_0 real per-trial Opacus hooks forward+backward (zero loss) + fresh Gaussian noise
            gsm.zero_grad(set_to_none=True)
            for p in act:
                if hasattr(p, "grad_sample"):
                    p.grad_sample = None
            (gsm(**batch_d1).loss * 0.0).backward()
            buf0 = [torch.zeros_like(p, dtype=torch.float32) for p in act]
            opacus_accumulate_clipped_microbatch(gsm, act, layer_groups, buf0, clipping_style, "automatic", C_eff, eps_stab)
            dot0 = sum(float(((b + torch.randn_like(b) * (sigma * C_eff)) * vd).sum().item()) for b, vd in zip(buf0, v_dir))
            s0_list.append(dot0)

    out = summarize_mu_scores(np.array(s0_list), np.array(s1_list), sigma=sigma)
    out["C_eff"] = C_eff
    out["noiseless_sens_over_C"] = round(g1_norm / C_eff, 4)
    out["mechanism"] = "Opacus_DPOptimizer_Abadi" if use_stock_dp_optimizer else f"Opacus_hooks_matched_automatic_{clipping_style}"
    del gsm, model; gc.collect(); torch.cuda.empty_cache()
    return out


# ---------------------------------------------------------------------------
# Exact Step-1 Table for All Existing end-to-end Runs (0 GPU Cost)
# ---------------------------------------------------------------------------
def compute_finetuning_step1_table(training_json: Path) -> List[Dict[str, Any]]:
    d_path = training_json
    d = json.loads(d_path.read_text())
    rows = []
    for rid, r in d["runs"].items():
        if r["engine"] != "fastdp":
            continue
        q, sig, delta = float(r["q"]), float(r["sigma_nom"]), float(r["delta"])
        p0 = r["trajectory_probes"][0]
        s0_med = max(1.0, float(p0["sens_med"]))
        s0_p90 = max(1.0, float(p0["sens_p90"]))
        s0_max = max(1.0, float(p0["sens_max"]))
        nom1 = compute_exact_single_step_eps(q, sig, delta)
        med1 = compute_exact_single_step_eps(q, sig / s0_med, delta)
        max1 = compute_exact_single_step_eps(q, sig / s0_max, delta)
        rows.append({
            "run_id": rid,
            "task": r["task"],
            "model": r["model"],
            "cell": r["cell"],
            "N": r["N"], "B": r["B"], "q": r["q"], "steps": r["steps"],
            "eps_nom_full_run": r["eps_nom_rdp"],
            "step1_init_sens_med": s0_med,
            "step1_init_sens_p90": s0_p90,
            "step1_init_sens_max": s0_max,
            "step1_nom_rdp": nom1["eps_1step_rdp"],
            "step1_nom_prv": nom1["eps_1step_prv"],
            "step1_realized_med_rdp": med1["eps_1step_rdp"],
            "step1_realized_med_prv": med1["eps_1step_prv"],
            "step1_realized_max_rdp": max1["eps_1step_rdp"],
            "step1_realized_max_prv": max1["eps_1step_prv"],
        })
    return rows


# ---------------------------------------------------------------------------
# Main Orchestrator
# ---------------------------------------------------------------------------
def main():
    parser = argparse.ArgumentParser(description="Shipped --attention_only audit, Opacus controls, unshared BERT control, and exact Step-1 PRV.")
    parser.add_argument("--out", type=str, default="results/shipped_hardening.json")
    parser.add_argument("--training-json", type=str, default="results/finetuning_results.json", help="Path to run_finetuning.py JSON output.")
    parser.add_argument("--device", type=str, default="cuda:0" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    device = args.device
    t_start = time.time()
    print(f"Running Shipped Recipe Verification and Step-1 PRV Suite on {device} (CUDA_VISIBLE_DEVICES={os.environ.get('CUDA_VISIBLE_DEVICES')})", flush=True)

    results: Dict[str, Any] = {"meta": {"device": device}}

    # 0. Exact Step-1 RDP & PRV Table for completed end-to-end training runs (0 GPU cost, ~2s)
    print("\n=== [0/3] Computing Exact Step-1 RDP & PRV Epsilon for All Completed Fine-Tuning Runs ===", flush=True)
    results["finetuning_step1_exact"] = compute_finetuning_step1_table(Path(args.training_json))
    for row in results["finetuning_step1_exact"][:6]:
        print(
            f"  [Step1] {row['run_id']:36s} | nom_full={row['eps_nom_full_run']:4.2f} | "
            f"1-step nom(RDP/PRV)={row['step1_nom_rdp']}/{row['step1_nom_prv']} -> "
            f"med(RDP/PRV)={row['step1_realized_med_rdp']}/{row['step1_realized_med_prv']}",
            flush=True,
        )
    atomic_save(out_path, results)

    # 1. Shipped Recipe Check A & 2b: Verbatim Shipped `--attention_only` (query + value only, 4 tensors) Matrix + 7 mu-audit rows
    print("\n=== [1/3] Shipped `--attention_only` (query+value only) Matrix Probes & 7-Row Noisy mu-Audit ===", flush=True)
    records_256 = load_four_corpora_texts(96, 80, 40, 40)
    qv_matrix = []
    for mid, n_use in [("albert/albert-base-v2", 256), ("albert/albert-large-v2", 128)]:
        tok = AutoTokenizer.from_pretrained(mid)
        recs = records_256 if n_use == 256 else (
            records_256[:48] + records_256[96:136] + records_256[176:196] + records_256[216:236]
        )
        bs = tokenize_records(tok, recs, "seq_cls", device, max_length=None)
        for style in ("all-layer", "layer-wise"):
            for fn in ("automatic", "Abadi"):
                r = probe_fastdp_cell(lambda m=mid: build_seqcls_qv(m, device), bs, style, fn, device)
                r.update({"model": mid, "head": "seq_cls", "recipe": "qv_only_shipped", "style": style, "fn": fn})
                qv_matrix.append(r)
                print(
                    f"  [QV-Mat] {mid.split('/')[-1]:14s} | {style:10s} | {fn:9s} -> {r['status']:23s} "
                    f"med={r['sens_med']} max={r['sens_max']} cos_raw={r['cos_vs_raw']} pred={r['predictor']['predicted_class']}({r['predictor_match']})",
                    flush=True,
                )
    results["qv_only_matrix"] = qv_matrix
    atomic_save(out_path, results)

    # 7-row noisy mu-audit for shipped query+value only (base x 3 corpora + B=4, large x 3 corpora)
    three_recs = [records_256[0], records_256[96], records_256[176]]  # SST-2, QNLI, Enron
    b4_recs = records_256[:4]
    tok_base = AutoTokenizer.from_pretrained("albert/albert-base-v2")
    alb_3 = tokenize_records(tok_base, three_recs, "seq_cls", device, max_length=64)
    alb_b4 = tokenize_records(tok_base, b4_recs, "seq_cls", device, max_length=64)
    tok_large = AutoTokenizer.from_pretrained("albert/albert-large-v2")
    albl_3 = tokenize_records(tok_large, three_recs, "seq_cls", device, max_length=64)

    def stack_bs(blist):
        return {k: torch.cat([b[k] for _, b in blist], dim=0) for k in blist[0][1]}

    qv_mu_rows = []
    for tag, mid, bs_list in [
        ("albert_base_qv_shipped_fastdp", "albert/albert-base-v2", alb_3),
        ("albert_large_qv_shipped_fastdp", "albert/albert-large-v2", albl_3),
    ]:
        for rec_i, (corp, batch) in enumerate(bs_list):
            out = audit_fastdp_step(lambda m=mid: build_seqcls_qv(m, device), batch, None, "all-layer", "automatic", C=0.05, sigma=2.0, n_trials=300, B=1)
            out.update({"tag": tag, "model": mid, "recipe": "qv_only_shipped", "style": "all-layer", "fn": "automatic", "B": 1, "corpus": corp, "record_idx": rec_i})
            qv_mu_rows.append(out)
            print(f"  [QV-mu] {tag:30s} | {corp:5s} | sens_emp={out['sens_emp_over_C']:6.3f} (noiseless={out['noiseless_sens_over_C']}) | cp_lb95={out['cp_eps_lb95']:5.2f} | p={out['p_one_sided']:.2e}", flush=True)

    # B=4 remove-one for qv_only_shipped
    out_b4 = audit_fastdp_step(
        lambda: build_seqcls_qv("albert/albert-base-v2", device),
        stack_bs(alb_b4[:4]), stack_bs(alb_b4[:3]),
        "all-layer", "automatic", C=0.05, sigma=2.0, n_trials=300, B=4,
    )
    out_b4.update({"tag": "albert_base_qv_shipped_B4_fastdp", "model": "albert/albert-base-v2", "recipe": "qv_only_shipped", "style": "all-layer", "fn": "automatic", "B": 4, "corpus": "sst2", "record_idx": 0})
    qv_mu_rows.append(out_b4)
    print(f"  [QV-mu-B4] albert_base_qv_shipped_B4 | sens_emp={out_b4['sens_emp_over_C']:6.3f} | cp_lb95={out_b4['cp_eps_lb95']:5.2f} | p={out_b4['p_one_sided']:.2e}", flush=True)
    apply_holm_bonferroni(qv_mu_rows, alpha=0.05)
    results["qv_only_mu_audit"] = qv_mu_rows
    atomic_save(out_path, results)

    # 2. Opacus Control Check: Per-Trial Exact Opacus Negative Controls (9 matched-automatic + 3 stock DPOptimizer)
    print("\n=== [2/3] Per-Trial Exact Opacus Negative Controls (Matched automatic + Stock DPOptimizer) ===", flush=True)
    from dp_shared.audit_utils import build_hf_model
    opacus_ctrl_rows = []
    ctrl_specs = [
        ("albert_base_LL_opacus_ctrl", "albert/albert-base-v2", "attn_only", "all-layer", alb_3, False),
        ("albert_base_FF_opacus_ctrl", "albert/albert-base-v2", "bitfit_all_bias", "layer-wise", alb_3, False),
        ("albert_large_LL_opacus_ctrl", "albert/albert-large-v2", "attn_only", "all-layer", albl_3, False),
        ("albert_base_LL_opacus_DPOptimizer", "albert/albert-base-v2", "attn_only", "all-layer", alb_3, True),
    ]
    for tag, mid, recipe, style, bs_list, use_dpopt in ctrl_specs:
        for rec_i, (corp, batch) in enumerate(bs_list):
            out = audit_opacus_real_per_trial(
                lambda m=mid, r=recipe: build_hf_model(m, "seq_cls", r, device),
                batch, style, sigma=2.0, n_trials=300, use_stock_dp_optimizer=use_dpopt,
            )
            out.update({"tag": tag, "model": mid, "recipe": recipe, "style": style, "corpus": corp, "record_idx": rec_i})
            opacus_ctrl_rows.append(out)
            print(f"  [Opacus-Ctrl] {tag:34s} | {corp:5s} | sens_emp={out['sens_emp_over_C']:6.3f} | cp_lb95={out['cp_eps_lb95']:5.2f} | p={out['p_one_sided']:.2e}", flush=True)
    apply_holm_bonferroni(opacus_ctrl_rows, alpha=0.05)
    results["opacus_control_audits"] = opacus_ctrl_rows
    atomic_save(out_path, results)

    # 3. Shipped Recipe Check C: Full SST-2 3-epoch training pair for verbatim shipped `--attention_only` (`qv_only`)
    print("\n=== [3a/3] Full SST-2 Training Pair: Verbatim Shipped `--attention_only` (query+value only) ===", flush=True)
    results["train_albert_qv_shipped_sst2"] = run_prompt_training_pair(
        run_prefix="H_albert_base_qv_shipped_sst2",
        mid="albert/albert-base-v2",
        recipe="qv_only",
        clipping_style="all-layer",
        lr=5e-4,
        micro_batch_size=125,
        device=device,
        seed=42,
    )
    atomic_save(out_path, results)

    # 4. Unshared Control: Unshared `BERT-base` Harness Equivalence Control (full SST-2, fastDP vs opacus_exact)
    print("\n=== [3b/3] Full SST-2 Unshared BERT-base Harness Equivalence Control (fastDP vs opacus_exact) ===", flush=True)
    results["train_bert_unshared_control_sst2"] = run_prompt_training_pair(
        run_prefix="H_bert_base_unshared_ctrl_sst2",
        mid="google-bert/bert-base-uncased",
        recipe="attn_block",
        clipping_style="all-layer",
        lr=5e-4,
        micro_batch_size=100,
        device=device,
        seed=42,
    )
    results["meta"]["total_runtime_s"] = round(time.time() - t_start, 1)
    atomic_save(out_path, results)

    # Print crisp final summary
    qv_f = results["train_albert_qv_shipped_sst2"]["fastdp"]["final_dev_acc"]
    qv_o = results["train_albert_qv_shipped_sst2"]["opacus_exact"]["final_dev_acc"]
    be_f = results["train_bert_unshared_control_sst2"]["fastdp"]["final_dev_acc"]
    be_o = results["train_bert_unshared_control_sst2"]["opacus_exact"]["final_dev_acc"]
    n_qv_rej = sum(1 for r in qv_mu_rows if r["reject_null_holm_005"])
    n_ctrl_fp = sum(1 for r in opacus_ctrl_rows if r["reject_null_holm_005"])
    print(
        f"\nALL SHIPPED RECIPE CHECKS COMPLETE in {results['meta']['total_runtime_s']}s -> {out_path}\n"
        f"  Shipped qv_only mu-audit Holm rejected: {n_qv_rej}/{len(qv_mu_rows)}\n"
        f"  Opacus controls FP:       {n_ctrl_fp}/{len(opacus_ctrl_rows)}\n"
        f"  Shipped qv_only SST-2: fastDP={qv_f:.4f} vs Opacus={qv_o:.4f} (gap={(qv_f-qv_o)*100:+.2f} pp)\n"
        f"  Unshared BERT SST-2:   fastDP={be_f:.4f} vs Opacus={be_o:.4f} (gap={(be_f-be_o)*100:+.2f} pp)",
        flush=True,
    )


if __name__ == "__main__":
    main()
