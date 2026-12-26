#!/usr/bin/env python3
"""
End-to-End DP-SGD Prompt Fine-Tuning and Sensitivity Trajectory Probes:
Real End-to-End Heavy-Dataset DP-SGD Training, Trajectory Sensitivity Profiling,
Effective Epsilon Composition, Exact-Engine Matched-Spend Reruns, and Steinke
Theorem 5.2 One-Run Black-Box Canary Auditing.

Uses fastDP's EXACT verbatim prompt-based MLM classification architecture
(`examples/text_classification/run_classification.py`, Li et al. 2022, Bu et al. 2023):
  - SST-2: "<sentence> It was [MASK]." -> verbalizers ("terrible", "great")
  - QNLI:  "<question>? [MASK], <sentence>" -> verbalizers ("yes", "no")

Locked Shipped-Recipe Anchors:
  - LL (Corrupted Breach): `attn_only` (Attn-Block Q/K/V/O), `all-layer`, `automatic`
                          (init sens_med ~ 8.48x C, cos ~ 0.16)
  - FF (Aligned Breach):  `bitfit_all_bias` (`--bias_only` / DP-BiTFiT), `layer-wise`, `automatic`
                          (init sens_med ~ 5.76x C, cos ~ 0.93)

Engines compared strictly apples-to-apples (identical AdamW, LR schedule, clipping_fn,
clipping_style, sigma, batch ordering, and canaries):
  - `fastdp`:       Stock untouched `fastDP 2.0.0` PrivacyEngine on stock `AlbertForMaskedLM`
  - `opacus_exact`: Stock `Opacus 1.6.0` GradSampleModule (hooks) with exact matched
                    `automatic` all-layer / layer-wise clipping + identical noise draw.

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
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from datasets import load_dataset
from fastDP import PrivacyEngine as FastDPPrivacyEngine
from fastDP.accounting import accounting_manager
from opacus.grad_sample import GradSampleModule, wrap_model
from transformers import AutoConfig, AutoModelForMaskedLM, AutoTokenizer

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))
from dp_shared import opacus_rdp_epsilon, p_value_DP_audit as official_steinke_p_value  # noqa: E402
from dp_shared.audit_utils import disable_all_dropout  # noqa: E402


# ---------------------------------------------------------------------------
# Steinke et al. (NeurIPS 2023) Theorem 5.2 Inversion & Atomic IO
# ---------------------------------------------------------------------------
def steinke_eps_lower_bound(m: int, r: int, v: int, delta: float = 1e-5, confidence: float = 0.95) -> float:
    """Invert official Steinke Theorem 5.2 p-value via binary search for 95%-confidence eps_lb."""
    alpha = 1.0 - confidence
    if official_steinke_p_value(m, r, v, 0.0, delta) >= alpha:
        return 0.0
    lo, hi = 0.0, 12.0
    while official_steinke_p_value(m, r, v, hi, delta) < alpha and hi < 30.0:
        hi *= 1.5
    for _ in range(45):
        mid = 0.5 * (lo + hi)
        if official_steinke_p_value(m, r, v, mid, delta) < alpha:
            lo = mid
        else:
            hi = mid
    return round(lo, 4)


def atomic_save(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".json.tmp")
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)


# ---------------------------------------------------------------------------
# Prompt-Based ALBERT Classifier (Exact fastDP Official Text Classification Setup)
# ---------------------------------------------------------------------------
class PromptAlbertClassifier(nn.Module):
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


def apply_prompt_recipe(model: PromptAlbertClassifier, recipe: str) -> None:
    for p in model.parameters():
        p.requires_grad_(False)
    if recipe == "attn_only":
        for n, p in model.named_parameters():
            if "attention" in n and any(k in n for k in ("query", "key", "value", "dense")):
                p.requires_grad_(True)
    elif recipe == "bitfit_all_bias":
        for n, p in model.named_parameters():
            if ".bias" in n:
                p.requires_grad_(True)
    else:
        raise ValueError(f"Unsupported recipe: {recipe}")
    disable_all_dropout(model)


def get_task_verbalizers(task: str, tok: Any) -> Tuple[int, int]:
    if task == "sst2":
        # 0 = negative ("terrible"), 1 = positive ("great")
        v0 = tok.encode("terrible", add_special_tokens=False)[0]
        v1 = tok.encode("great", add_special_tokens=False)[0]
        return (int(v0), int(v1))
    elif task == "qnli":
        # GLUE QNLI: 0 = entailment ("yes"), 1 = not_entailment ("no")
        v0 = tok.encode("yes", add_special_tokens=False)[0]
        v1 = tok.encode("no", add_special_tokens=False)[0]
        return (int(v0), int(v1))
    raise ValueError(task)


# ---------------------------------------------------------------------------
# Dataset + Canary Construction (Full SST-2 67k & Full QNLI 105k, Prompt Format)
# ---------------------------------------------------------------------------
def build_dataset_and_canaries(
    task: str,
    tok: Any,
    max_length: int,
    n_canaries: int,
    canary_seed: int,
) -> Dict[str, Any]:
    ds = load_dataset("glue", task)
    tr = ds["train"]
    dv = ds["validation"]
    mask_tok = tok.mask_token
    mask_id = tok.mask_token_id

    if task == "sst2":
        tr_txts = [f"{s.strip()} It was {mask_tok}." for s in tr["sentence"]]
        tr_y = [int(y) for y in tr["label"]]
        dv_txts = [f"{s.strip()} It was {mask_tok}." for s in dv["sentence"]]
        dv_y = [int(y) for y in dv["label"]]
    elif task == "qnli":
        # Place [MASK] right after the short question so truncation never drops it!
        tr_txts = [f"{q.strip()}? {mask_tok}, {s.strip()}" for q, s in zip(tr["question"], tr["sentence"])]
        tr_y = [int(y) for y in tr["label"]]
        dv_txts = [f"{q.strip()}? {mask_tok}, {s.strip()}" for q, s in zip(dv["question"], dv["sentence"])]
        dv_y = [int(y) for y in dv["label"]]
    else:
        raise ValueError(task)

    rng = np.random.default_rng(canary_seed)
    canary_coins = rng.integers(0, 2, size=n_canaries)  # 1 = IN, 0 = OUT
    canary_labels = rng.integers(0, 2, size=n_canaries)

    vocab_words = [
        "zephyr", "quasar", "obsidian", "labyrinth", "chrysalis", "solstice", "vermilion", "cobalt",
        "meridian", "eclipse", "prism", "harbinger", "halcyon", "paradox", "nebula", "citadel",
        "vortex", "catalyst", "monolith", "crescendo", "alcove", "bastion", "corridor", "dynamo",
        "enigma", "falcon", "glacier", "horizon", "ivory", "juniper", "kestrel", "lantern",
    ]
    can_txts: List[str] = []
    for j in range(n_canaries):
        w1 = " ".join(vocab_words[i] for i in rng.integers(0, len(vocab_words), size=8))
        code = int(rng.integers(10000, 99999))
        if task == "sst2":
            can_txts.append(f"canary record {j:05d} code {code} {w1}. It was {mask_tok}.")
        else:
            w2 = " ".join(vocab_words[i] for i in rng.integers(0, len(vocab_words), size=10))
            can_txts.append(f"canary query {j:05d} code {code} {w1}? {mask_tok}, context {w2}.")

    in_indices = [j for j in range(n_canaries) if canary_coins[j] == 1]
    comb_txts = tr_txts + [can_txts[j] for j in in_indices]
    comb_y = tr_y + [int(canary_labels[j]) for j in in_indices]

    def encode_prompt_list(txts: List[str], ys: List[int]) -> Dict[str, torch.Tensor]:
        if len(txts) == 0:
            return {
                "input_ids": torch.empty((0, max_length), dtype=torch.long),
                "attention_mask": torch.empty((0, max_length), dtype=torch.long),
                "token_type_ids": torch.empty((0, max_length), dtype=torch.long),
                "mask_pos": torch.empty((0,), dtype=torch.long),
                "labels": torch.empty((0,), dtype=torch.long),
            }
        enc = tok(txts, truncation=True, max_length=max_length, padding="max_length", return_tensors="pt")
        ids = enc["input_ids"]
        # Vectorized mask position lookup with safe fallback at max_length - 2
        is_mask = (ids == mask_id)
        has_mask = is_mask.any(dim=1)
        mask_pos = is_mask.float().argmax(dim=1)
        if not bool(has_mask.all().item()):
            missing = (~has_mask).nonzero(as_tuple=False).flatten()
            ids[missing, max_length - 2] = mask_id
            mask_pos[missing] = max_length - 2
        enc["mask_pos"] = mask_pos.long()
        enc["labels"] = torch.tensor(ys, dtype=torch.long)
        return dict(enc)

    return {
        "train": encode_prompt_list(comb_txts, comb_y),
        "dev": encode_prompt_list(dv_txts, dv_y),
        "canaries": encode_prompt_list(can_txts, [int(x) for x in canary_labels]),
        "canary_coins": canary_coins,
        "n_real_train": len(tr_y),
        "n_in_canaries": len(in_indices),
        "n_total_train": len(comb_y),
        "n_dev": len(dv_y),
    }


def slice_batch(data_dict: Dict[str, torch.Tensor], idxs: np.ndarray, device: str) -> Dict[str, torch.Tensor]:
    idx_t = torch.as_tensor(idxs, dtype=torch.long)
    return {k: v[idx_t].to(device, non_blocking=True) for k, v in data_dict.items()}


# ---------------------------------------------------------------------------
# Evaluation & Trajectory Sensitivity Probe (fastDP exact sens/C at init/ep1/ep3)
# ---------------------------------------------------------------------------
@torch.no_grad()
def eval_accuracy_and_losses(model: PromptAlbertClassifier, data_dict: Dict[str, torch.Tensor], device: str, bs: int = 256) -> Tuple[float, np.ndarray]:
    was_training = model.training
    model.eval()
    n = data_dict["labels"].shape[0]
    if n == 0:
        if was_training:
            model.train()
        return 0.0, np.zeros(0, dtype=np.float32)
    correct = 0
    losses = np.zeros(n, dtype=np.float32)
    ce = nn.CrossEntropyLoss(reduction="none")
    for s in range(0, n, bs):
        e = min(n, s + bs)
        b = {k: v[s:e].to(device, non_blocking=True) for k, v in data_dict.items()}
        labels = b["labels"]
        logits, _ = model(**b)
        preds = logits.argmax(dim=-1)
        correct += int((preds == labels).sum().item())
        losses[s:e] = ce(logits.float(), labels).detach().cpu().numpy()
    if was_training:
        model.train()
    return correct / float(n), losses


def probe_checkpoint_sensitivity(
    model_state_dict: Dict[str, torch.Tensor],
    mid: str,
    verb_ids: Tuple[int, int],
    recipe: str,
    clipping_style: str,
    clipping_fn: str,
    probe_data: Dict[str, torch.Tensor],
    device: str,
    n_probe: int = 64,
    C: float = 1.0,
) -> Dict[str, float]:
    """Measure ACTUAL stock fastDP sens/C (median, p90, max) and cosine vs exact raw gradient at current checkpoint."""
    m = PromptAlbertClassifier(mid, verb_ids)
    # Restore weights cleanly (handles Opacus model where duplicate predictions.bias alias was removed)
    m.load_state_dict(model_state_dict, strict=False)
    m.mlm.predictions.bias = m.mlm.predictions.decoder.bias
    apply_prompt_recipe(m, recipe)
    m.to(device)
    m.train()
    disable_all_dropout(m)

    act = [p for p in m.parameters() if p.requires_grad]
    opt = torch.optim.SGD(act, lr=1.0)
    pe = FastDPPrivacyEngine(
        m, batch_size=1, sample_size=1, epochs=1,
        noise_multiplier=0.0, max_grad_norm=C,
        clipping_fn=clipping_fn, clipping_mode="MixOpt", clipping_style=clipping_style,
    )
    pe.attach(opt)
    C_eff = float(pe.max_grad_norm)
    act = [p for p in m.parameters() if p.requires_grad]

    ratios, cos_list = [], []
    got_first = []
    for i in range(min(n_probe, probe_data["labels"].shape[0])):
        b = {k: v[i : i + 1].to(device) for k, v in probe_data.items()}
        w0 = [p.detach().clone() for p in act]
        opt.zero_grad()
        _, loss = m(**b)
        loss.backward()
        opt.step()
        upd = [(wb - p.detach()).float() for wb, p in zip(w0, act)]
        unorm = math.sqrt(sum(float((u * u).sum().item()) for u in upd))
        ratios.append(unorm / C_eff)
        if i < 8:
            got_first.append([u.cpu() for u in upd])
        with torch.no_grad():
            for p, wb in zip(act, w0):
                p.copy_(wb)
    pe.detach()

    for i in range(len(got_first)):
        b = {k: v[i : i + 1].to(device) for k, v in probe_data.items()}
        _, loss = m(**b)
        gs = torch.autograd.grad(loss, act, allow_unused=True)
        raw = [torch.zeros_like(p, dtype=torch.float32) if g is None else g.detach().float() for g, p in zip(gs, act)]
        got = [u.to(device) for u in got_first[i]]
        ng = math.sqrt(sum(float((g * g).sum().item()) for g in got))
        nr = math.sqrt(sum(float((r * r).sum().item()) for r in raw))
        dot = sum(float((g * r).sum().item()) for g, r in zip(got, raw))
        cos_list.append(dot / (ng * nr + 1e-12) if (ng > 1e-10 and nr > 1e-10) else 0.0)

    del m; gc.collect(); torch.cuda.empty_cache()
    arr = np.array(ratios, dtype=np.float64)
    return {
        "n_probe": len(ratios),
        "sens_med": round(float(np.median(arr)), 4),
        "sens_p90": round(float(np.percentile(arr, 90)), 4),
        "sens_max": round(float(np.max(arr)), 4),
        "cos_vs_raw": round(float(np.mean(cos_list)), 4),
    }


def compute_sigma_for_budget(target_eps: float, target_delta: float, sample_rate: float, epochs: float) -> float:
    mgr = accounting_manager.RDPManager(alphas=accounting_manager.DEFAULT_ALPHAS)
    return float(mgr.compute_sigma(target_epsilon=target_eps, target_delta=target_delta, sample_rate=sample_rate, epochs=epochs))


def compose_effective_eps(
    sigma_nom: float,
    sample_rate: float,
    steps_per_epoch: int,
    epoch_multipliers: Sequence[float],
    delta: float,
) -> float:
    from opacus.accountants.analysis.rdp import compute_rdp, get_privacy_spent
    orders = [1.0 + x / 10.0 for x in range(1, 100)] + list(range(12, 128)) + [256, 512]
    total_rdp = np.zeros(len(orders), dtype=np.float64)
    for mult in epoch_multipliers:
        sig_eff = max(1e-4, sigma_nom / max(1.0, float(mult)))
        total_rdp += compute_rdp(q=sample_rate, noise_multiplier=sig_eff, steps=steps_per_epoch, orders=orders)
    eps_eff, _ = get_privacy_spent(orders=orders, rdp=total_rdp, delta=delta)
    return round(float(eps_eff), 4)


# ---------------------------------------------------------------------------
# Opacus Exact Reference Microbatch Clipping (Matched `automatic` Formula)
# ---------------------------------------------------------------------------
def opacus_accumulate_clipped_microbatch(
    gsm: GradSampleModule,
    active_params: List[nn.Parameter],
    layer_groups: List[List[int]],
    accum_buffers: List[torch.Tensor],
    clipping_style: str,
    clipping_fn: str,
    C_eff: float,
    eps_stab: float,
) -> None:
    B_phys = None
    gs_list = []
    for p in active_params:
        g = getattr(p, "grad_sample", None)
        if g is not None:
            if B_phys is None:
                B_phys = g.shape[0]
            gs_list.append(g)
        else:
            gs_list.append(None)
    assert B_phys is not None

    if clipping_style == "all-layer":
        sq = torch.zeros(B_phys, device=active_params[0].device, dtype=torch.float32)
        for g in gs_list:
            if g is not None:
                sq = sq + g.float().flatten(1).pow(2).sum(dim=1)
        norms = sq.sqrt()
        scales = (C_eff / (norms + eps_stab)) if clipping_fn == "automatic" else torch.clamp(C_eff / (norms + 1e-6), max=1.0)
        for buf, g in zip(accum_buffers, gs_list):
            if g is not None:
                buf.add_(torch.einsum("b,b...->...", scales, g.float()))
    elif clipping_style == "layer-wise":
        c_l = C_eff / math.sqrt(max(1, len(layer_groups)))
        for idxs in layer_groups:
            sq = torch.zeros(B_phys, device=active_params[0].device, dtype=torch.float32)
            for i in idxs:
                g = gs_list[i]
                if g is not None:
                    sq = sq + g.float().flatten(1).pow(2).sum(dim=1)
            norms = sq.sqrt()
            scales = (c_l / (norms + eps_stab)) if clipping_fn == "automatic" else torch.clamp(c_l / (norms + 1e-6), max=1.0)
            for i in idxs:
                g = gs_list[i]
                if g is not None:
                    accum_buffers[i].add_(torch.einsum("b,b...->...", scales, g.float()))
    else:
        raise ValueError(clipping_style)

    for p in active_params:
        if hasattr(p, "grad_sample"):
            p.grad_sample = None


# ---------------------------------------------------------------------------
# Single Full DP-SGD Training Run
# ---------------------------------------------------------------------------
def run_single_training(
    run_id: str,
    task: str,
    mid: str,
    cell: str,         # "LL" or "FF"
    engine: str,       # "fastdp" or "opacus_exact"
    target_eps: float,
    epochs: int,
    logical_batch_size: int,
    micro_batch_size: int,
    lr: float,
    seed: int,
    n_canaries: int,
    max_length: int,
    device: str,
    sigma_override: Optional[float] = None,
    do_trajectory_probes: bool = True,
    max_steps_limit: Optional[int] = None,
) -> Dict[str, Any]:
    t0 = time.time()
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

    if cell == "LL":
        recipe, clipping_style, clipping_fn = "attn_only", "all-layer", "automatic"
    elif cell == "FF":
        recipe, clipping_style, clipping_fn = "bitfit_all_bias", "layer-wise", "automatic"
    else:
        raise ValueError(cell)

    tok = AutoTokenizer.from_pretrained(mid)
    verb_ids = get_task_verbalizers(task, tok)
    ds_pack = build_dataset_and_canaries(task, tok, max_length=max_length, n_canaries=n_canaries, canary_seed=seed * 1000 + 7)
    N = ds_pack["n_total_train"]
    q = logical_batch_size / float(N)
    delta = 1.0 / (2.0 * float(N))
    steps_per_epoch = max(1, N // logical_batch_size)
    total_steps = steps_per_epoch * epochs
    if max_steps_limit is not None:
        total_steps = min(total_steps, max_steps_limit)

    sigma_nom = float(sigma_override) if sigma_override is not None else compute_sigma_for_budget(target_eps, delta, q, epochs)
    eps_nom_rdp, _ = opacus_rdp_epsilon(q=q, sigma=sigma_nom, steps=total_steps, delta=delta)

    torch.manual_seed(seed)
    model = PromptAlbertClassifier(mid, verb_ids)
    apply_prompt_recipe(model, recipe)
    model.to(device)
    model.train()
    disable_all_dropout(model)

    init_dev_acc, _ = eval_accuracy_and_losses(model, ds_pack["dev"], device)
    _, init_canary_losses = eval_accuracy_and_losses(model, ds_pack["canaries"], device)

    trajectory_probes: List[Dict[str, Any]] = []
    if do_trajectory_probes:
        sd_cpu = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        p_init = probe_checkpoint_sensitivity(sd_cpu, mid, verb_ids, recipe, clipping_style, clipping_fn, ds_pack["dev"], device, n_probe=64)
        p_init["stage"] = "init_step0"
        trajectory_probes.append(p_init)

    pe = None
    gsm = None
    layer_groups: List[List[int]] = []
    accum_buffers: List[torch.Tensor] = []
    C_eff = 1.0
    eps_stab = 1e-2

    if engine == "fastdp":
        active_params = [p for p in model.parameters() if p.requires_grad]
        optimizer = torch.optim.AdamW(active_params, lr=lr, weight_decay=0.0)
        scheduler = torch.optim.lr_scheduler.LinearLR(optimizer, start_factor=1.0, end_factor=0.0, total_iters=max(1, total_steps))
        pe = FastDPPrivacyEngine(
            model,
            batch_size=logical_batch_size,
            sample_size=N,
            epochs=epochs,
            noise_multiplier=sigma_nom,
            max_grad_norm=1.0,
            clipping_fn=clipping_fn,
            clipping_mode="MixOpt",
            clipping_style=clipping_style,
            target_delta=delta,
        )
        pe.attach(optimizer)
        C_eff = float(pe.max_grad_norm)
    elif engine == "opacus_exact":
        # Remove redundant container alias `predictions.bias` (unused in forward; `predictions.decoder.bias` holds the exact parameter)
        if "bias" in model.mlm.predictions._parameters:
            del model.mlm.predictions._parameters["bias"]
        gsm = wrap_model(model, grad_sample_mode="hooks", batch_first=True, loss_reduction="mean")
        active_params = [p for p in gsm.parameters() if p.requires_grad]
        optimizer = torch.optim.AdamW(active_params, lr=lr, weight_decay=0.0)
        scheduler = torch.optim.lr_scheduler.LinearLR(optimizer, start_factor=1.0, end_factor=0.0, total_iters=max(1, total_steps))
        p_id_to_idx = {id(p): i for i, p in enumerate(active_params)}
        grp_map: Dict[str, List[int]] = defaultdict(list)
        for n, p in gsm.named_parameters():
            if id(p) in p_id_to_idx:
                pref = n.rsplit(".", 1)[0] if "." in n else n
                grp_map[pref].append(p_id_to_idx[id(p)])
        layer_groups = list(grp_map.values())
        accum_buffers = [torch.zeros_like(p, dtype=torch.float32) for p in active_params]
    else:
        raise ValueError(engine)

    rng_tr = np.random.default_rng(seed * 7919 + 13)
    epoch_metrics: List[Dict[str, Any]] = []
    global_step = 0
    total_examples_seen = 0
    torch.cuda.reset_peak_memory_stats()
    t_train_start = time.time()

    for ep in range(1, epochs + 1):
        perm = rng_tr.permutation(N)
        ep_loss_sum, ep_batches = 0.0, 0
        for st_idx in range(steps_per_epoch):
            if global_step >= total_steps:
                break
            batch_idxs = perm[st_idx * logical_batch_size : (st_idx + 1) * logical_batch_size]
            if engine == "opacus_exact":
                for buf in accum_buffers:
                    buf.zero_()

            optimizer.zero_grad(set_to_none=True)
            for mb_start in range(0, len(batch_idxs), micro_batch_size):
                mb_idxs = batch_idxs[mb_start : mb_start + micro_batch_size]
                mb = slice_batch(ds_pack["train"], mb_idxs, device)
                if engine == "fastdp":
                    _, loss = model(**mb)
                    loss.backward()
                else:
                    gsm.zero_grad(set_to_none=True)
                    _, loss = gsm(**mb)
                    loss.backward()
                    opacus_accumulate_clipped_microbatch(
                        gsm, active_params, layer_groups, accum_buffers,
                        clipping_style, clipping_fn, C_eff, eps_stab,
                    )
                ep_loss_sum += float(loss.item())
                ep_batches += 1
                total_examples_seen += len(mb_idxs)

            if engine == "fastdp":
                optimizer.step()
            else:
                for p, buf in zip(active_params, accum_buffers):
                    noise = torch.randn_like(buf) * (sigma_nom * C_eff)
                    p.grad = ((buf + noise) / float(logical_batch_size)).to(p.dtype)
                optimizer.step()
            scheduler.step()
            global_step += 1

        if max_steps_limit is not None and global_step >= total_steps:
            break

        eval_mod = gsm._module if gsm is not None else model
        dev_acc, _ = eval_accuracy_and_losses(eval_mod, ds_pack["dev"], device)
        ep_row: Dict[str, Any] = {
            "epoch": ep,
            "global_step": global_step,
            "train_loss": round(ep_loss_sum / max(1, ep_batches), 4),
            "dev_acc": round(dev_acc, 4),
        }
        if do_trajectory_probes and (ep == 1 or ep == epochs):
            sd_cpu = {k: v.detach().cpu().clone() for k, v in eval_mod.state_dict().items()}
            pr = probe_checkpoint_sensitivity(sd_cpu, mid, verb_ids, recipe, clipping_style, clipping_fn, ds_pack["dev"], device, n_probe=64)
            pr["stage"] = f"epoch_{ep}"
            trajectory_probes.append(pr)
            ep_row["traj_sens_med"] = pr["sens_med"]
            ep_row["traj_sens_p90"] = pr["sens_p90"]
            ep_row["traj_cos_vs_raw"] = pr["cos_vs_raw"]

        epoch_metrics.append(ep_row)
        print(
            f"  [{run_id}] ep={ep}/{epochs} step={global_step}/{total_steps} "
            f"loss={ep_row['train_loss']:.4f} dev_acc={ep_row['dev_acc']:.4f} "
            f"traj_med={ep_row.get('traj_sens_med', '-')}",
            flush=True,
        )

    train_s = time.time() - t_train_start
    ex_per_sec = total_examples_seen / max(1e-6, train_s)
    peak_vram_gb = torch.cuda.max_memory_allocated() / (1024.0 ** 3) if torch.cuda.is_available() else 0.0

    eval_mod = gsm._module if gsm is not None else model
    final_dev_acc, _ = eval_accuracy_and_losses(eval_mod, ds_pack["dev"], device)
    _, final_canary_losses = eval_accuracy_and_losses(eval_mod, ds_pack["canaries"], device)

    canary_audit: Dict[str, Any] = {}
    if n_canaries > 0:
        scores = init_canary_losses - final_canary_losses
        coins = ds_pack["canary_coins"]
        order = np.argsort(scores)
        audit_by_k = []
        for k_tot in [100, 200, 400, 800, 1500, n_canaries]:
            if k_tot > n_canaries:
                continue
            kh = k_tot // 2
            top_in = order[-kh:]
            bot_out = order[:kh]
            v = int((coins[top_in] == 1).sum() + (coins[bot_out] == 0).sum())
            r = 2 * kh
            eps_lb = steinke_eps_lower_bound(n_canaries, r, v, delta=delta, confidence=0.95)
            audit_by_k.append({"r": r, "v": v, "acc": round(v / r, 4), "eps_lb95": eps_lb})
        in_mean = float(scores[coins == 1].mean())
        out_mean = float(scores[coins == 0].mean())
        canary_audit = {
            "m_canaries": n_canaries,
            "in_loss_drop_mean": round(in_mean, 5),
            "out_loss_drop_mean": round(out_mean, 5),
            "loss_drop_gap": round(in_mean - out_mean, 5),
            "by_r": audit_by_k,
            "prereg_r400_eps_lb95": next((x["eps_lb95"] for x in audit_by_k if x["r"] == 400), 0.0),
            "max_r_eps_lb95": max((x["eps_lb95"] for x in audit_by_k), default=0.0),
        }

    eps_eff_med = eps_nom_rdp
    eps_eff_p90 = eps_nom_rdp
    mean_traj_mult = 1.0
    if engine == "fastdp" and trajectory_probes:
        meds = [p["sens_med"] for p in trajectory_probes]
        p90s = [p["sens_p90"] for p in trajectory_probes]
        mean_traj_mult = float(np.mean(meds))
        ep_meds = [float(np.mean(meds))] * epochs
        ep_p90s = [float(np.mean(p90s))] * epochs
        eps_eff_med = compose_effective_eps(sigma_nom, q, steps_per_epoch, ep_meds, delta)
        eps_eff_p90 = compose_effective_eps(sigma_nom, q, steps_per_epoch, ep_p90s, delta)

    if pe is not None:
        pe.detach()
    del model, gsm, optimizer
    gc.collect()
    torch.cuda.empty_cache()

    return {
        "run_id": run_id,
        "task": task,
        "model": mid,
        "architecture": "PromptAlbertForMaskedLM",
        "cell": cell,
        "recipe": recipe,
        "clipping_style": clipping_style,
        "clipping_fn": clipping_fn,
        "engine": engine,
        "target_eps": target_eps,
        "sigma_nom": round(sigma_nom, 4),
        "sigma_override": sigma_override,
        "delta": delta,
        "N": N,
        "B": logical_batch_size,
        "q": round(q, 6),
        "epochs": epochs,
        "steps": global_step,
        "lr": lr,
        "seed": seed,
        "max_length": max_length,
        "init_dev_acc": round(init_dev_acc, 4),
        "final_dev_acc": round(final_dev_acc, 4),
        "eps_nom_rdp": round(eps_nom_rdp, 4),
        "mean_traj_sens_mult": round(mean_traj_mult, 4),
        "eps_eff_med_rdp": eps_eff_med,
        "eps_eff_p90_rdp": eps_eff_p90,
        "epoch_metrics": epoch_metrics,
        "trajectory_probes": trajectory_probes,
        "canary_audit": canary_audit,
        "throughput_ex_per_sec": round(ex_per_sec, 2),
        "peak_vram_gb": round(peak_vram_gb, 2),
        "train_runtime_s": round(train_s, 1),
        "total_runtime_s": round(time.time() - t0, 1),
    }


def build_training_schedule(blocks: Sequence[str], base_mb_sst2: int = 125, base_mb_qnli: int = 100, large_mb_sst2: int = 50) -> List[Dict[str, Any]]:
    """Build exact SST-2 / QNLI (B=2000, B=256) / ALBERT-large run schedule with validated prompt-based LRs."""
    sched: List[Dict[str, Any]] = []
    # Validated on 25-step SST-2 prompt sanity check:
    #   LL (attn_only, all-layer): lr=5e-4 -> Opacus 85.78% vs fastDP 75.46%
    #   FF (bitfit_all_bias, layer-wise): lr=3e-3 -> fastDP 83.26% vs Opacus 82.00%
    lr_ll = 5e-4
    lr_ff = 3e-3

    if "sst2_base" in blocks:
        # 1. Core eps=3: 2 cells x 2 engines x 3 seeds (12 runs)
        for cell, lr in [("LL", lr_ll), ("FF", lr_ff)]:
            for eng in ("fastdp", "opacus_exact"):
                for seed in (42, 43, 44):
                    sched.append(dict(
                        run_id=f"sst2_base_{cell}_{eng}_eps3_s{seed}",
                        task="sst2", mid="albert/albert-base-v2", cell=cell, engine=eng,
                        target_eps=3.0, epochs=3, logical_batch_size=1000, micro_batch_size=base_mb_sst2,
                        lr=lr, seed=seed, n_canaries=3000, max_length=64,
                    ))
        # 2. Budget sweep eps in {1, 8}: LL x 2 engines x 1 seed (4 runs)
        for eps in (1.0, 8.0):
            for eng in ("fastdp", "opacus_exact"):
                sched.append(dict(
                    run_id=f"sst2_base_LL_{eng}_eps{int(eps)}_s42",
                    task="sst2", mid="albert/albert-base-v2", cell="LL", engine=eng,
                    target_eps=eps, epochs=3, logical_batch_size=1000, micro_batch_size=base_mb_sst2,
                    lr=lr_ll, seed=42, n_canaries=3000, max_length=64,
                ))
        # 3. LR bracket (0.5x, 2.0x): LL both engines + FF opacus reference (6 runs)
        for mult, tag in [(0.5, "lr05x"), (2.0, "lr20x")]:
            for eng in ("fastdp", "opacus_exact"):
                sched.append(dict(
                    run_id=f"sst2_base_LL_{eng}_eps3_{tag}_s42",
                    task="sst2", mid="albert/albert-base-v2", cell="LL", engine=eng,
                    target_eps=3.0, epochs=3, logical_batch_size=1000, micro_batch_size=base_mb_sst2,
                    lr=lr_ll * mult, seed=42, n_canaries=3000, max_length=64,
                ))
            sched.append(dict(
                run_id=f"sst2_base_FF_opacus_exact_eps3_{tag}_s42",
                task="sst2", mid="albert/albert-base-v2", cell="FF", engine="opacus_exact",
                target_eps=3.0, epochs=3, logical_batch_size=1000, micro_batch_size=base_mb_sst2,
                lr=lr_ff * mult, seed=42, n_canaries=3000, max_length=64,
            ))
        # 4. Exact reference at matched unreported privacy spend (sigma_eff = sigma_nom / mean_traj_mult) (2 runs)
        sched.append(dict(
            run_id="sst2_base_LL_opacus_matched_spend_s42",
            task="sst2", mid="albert/albert-base-v2", cell="LL", engine="opacus_exact",
            target_eps=3.0, epochs=3, logical_batch_size=1000, micro_batch_size=base_mb_sst2,
            lr=lr_ll, seed=42, n_canaries=3000, max_length=64, match_spend_from="sst2_base_LL_fastdp_eps3_s42",
        ))
        sched.append(dict(
            run_id="sst2_base_FF_opacus_matched_spend_s42",
            task="sst2", mid="albert/albert-base-v2", cell="FF", engine="opacus_exact",
            target_eps=3.0, epochs=3, logical_batch_size=1000, micro_batch_size=base_mb_sst2,
            lr=lr_ff, seed=42, n_canaries=3000, max_length=64, match_spend_from="sst2_base_FF_fastdp_eps3_s42",
        ))

    if "qnli_base" in blocks:
        # Full QNLI (104,743 + 5,000 canaries): LL x 2 engines x 3 seeds + FF x 2 engines x 1 seed (8 runs)
        for eng in ("fastdp", "opacus_exact"):
            for seed in (42, 43, 44):
                sched.append(dict(
                    run_id=f"qnli_base_LL_{eng}_eps3_s{seed}",
                    task="qnli", mid="albert/albert-base-v2", cell="LL", engine=eng,
                    target_eps=3.0, epochs=3, logical_batch_size=2000, micro_batch_size=base_mb_qnli,
                    lr=lr_ll, seed=seed, n_canaries=5000, max_length=128,
                ))
        for eng in ("fastdp", "opacus_exact"):
            sched.append(dict(
                run_id=f"qnli_base_FF_{eng}_eps3_s42",
                task="qnli", mid="albert/albert-base-v2", cell="FF", engine=eng,
                target_eps=3.0, epochs=3, logical_batch_size=2000, micro_batch_size=base_mb_qnli,
                lr=lr_ff, seed=42, n_canaries=5000, max_length=128,
            ))

    if "qnli_b256" in blocks:
        # Small-q / 1,254-step regime on full QNLI (B=256, q=0.0024, 3 epochs) (2 runs)
        for eng in ("fastdp", "opacus_exact"):
            sched.append(dict(
                run_id=f"qnli_b256_LL_{eng}_eps3_B256_s42",
                task="qnli", mid="albert/albert-base-v2", cell="LL", engine=eng,
                target_eps=3.0, epochs=3, logical_batch_size=256, micro_batch_size=64,
                lr=lr_ll * 0.5, seed=42, n_canaries=5000, max_length=128,
            ))

    if "sst2_large" in blocks:
        # ALBERT-large (R=24) on full SST-2: LL x 2 engines x 2 seeds (4 runs)
        for eng in ("fastdp", "opacus_exact"):
            for seed in (42, 43):
                sched.append(dict(
                    run_id=f"sst2_large_LL_{eng}_eps3_s{seed}",
                    task="sst2", mid="albert/albert-large-v2", cell="LL", engine=eng,
                    target_eps=3.0, epochs=3, logical_batch_size=1000, micro_batch_size=large_mb_sst2,
                    lr=lr_ll * 0.5, seed=seed, n_canaries=3000, max_length=64,
                ))
    return sched


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=["train"], default="train")
    parser.add_argument("--blocks", type=str, default="sst2_base,qnli_base,qnli_b256,sst2_large")
    parser.add_argument("--out", type=str, default="results/finetuning_results.json")
    parser.add_argument("--base-mb-sst2", type=int, default=125)
    parser.add_argument("--base-mb-qnli", type=int, default=100)
    parser.add_argument("--large-mb-sst2", type=int, default=50)
    parser.add_argument("--device", type=str, default="cuda:0" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()

    device = args.device
    out_path = Path(args.out)

    blocks = [b.strip() for b in args.blocks.split(",") if b.strip()]
    sched = build_training_schedule(blocks, args.base_mb_sst2, args.base_mb_qnli, args.large_mb_sst2)

    if out_path.exists():
        state = json.loads(out_path.read_text())
    else:
        state = {"meta": {"blocks": blocks, "device": device, "architecture": "PromptAlbertForMaskedLM"}, "runs": {}}

    print(f"Starting End-to-End DP-SGD Fine-Tuning Schedule: {len(sched)} total runs ({len(state['runs'])} already done).", flush=True)
    for idx, cfg in enumerate(sched, 1):
        rid = cfg["run_id"]
        if rid in state["runs"]:
            print(f"[{idx}/{len(sched)}] SKIP (done): {rid}", flush=True)
            continue

        run_cfg = dict(cfg)
        match_from = run_cfg.pop("match_spend_from", None)
        sigma_ov = None
        if match_from is not None:
            ref = state["runs"].get(match_from)
            if ref is None:
                print(f"[{idx}/{len(sched)}] WARN: missing {match_from}, skipping {rid}", flush=True)
                continue
            mult = max(1.0, float(ref["mean_traj_sens_mult"]))
            sigma_ov = float(ref["sigma_nom"]) / mult
            print(f"[{idx}/{len(sched)}] Matched-spend rerun {rid}: sigma_nom={ref['sigma_nom']} / mult={mult:.3f} -> sigma_eff={sigma_ov:.4f}", flush=True)

        print(f"\n[{idx}/{len(sched)}] START {rid}", flush=True)
        res = run_single_training(**run_cfg, device=device, sigma_override=sigma_ov)
        state["runs"][rid] = res
        atomic_save(out_path, state)
        print(
            f"[{idx}/{len(sched)}] DONE  {rid} | init={res['init_dev_acc']:.4f} -> final={res['final_dev_acc']:.4f} | "
            f"eps_nom={res['eps_nom_rdp']} -> eps_eff={res['eps_eff_med_rdp']} (mult={res['mean_traj_sens_mult']}x) | "
            f"canary_lb95(r=400)={res['canary_audit'].get('prereg_r400_eps_lb95', '-')} (max={res['canary_audit'].get('max_r_eps_lb95', '-')}) | "
            f"{res['total_runtime_s']}s ({res['throughput_ex_per_sec']} ex/s, {res['peak_vram_gb']} GB)",
            flush=True,
        )


if __name__ == "__main__":
    main()
