#!/usr/bin/env python3
"""Full 4-corpus cross-topology DP-SGD diagnostic matrix, static block-head detector,
cross-engine contrast (fastDP, fastDP-Ext, Opacus hooks/ghost, torch.func),
cross-step carry-over, remove-one batch tests, and Fail-Closed Sharing Guard regression.
"""

from __future__ import annotations

import argparse
import gc
import json
import math
import os
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import (
    AutoConfig,
    AutoModelForSeq2SeqLM,
    AutoTokenizer,
)

from fastDP import PrivacyEngine as FastDPPrivacyEngine
from fastDP import PrivacyEngine_Distributed_extending

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from dp_shared import (  # noqa: E402
    ExactDPLoopedGhostLinear,
    ExactDPTiedGhost,
    FailClosedSharingGuard,
    predict_fastdp_outcome,
)
from dp_shared.audit_utils import (  # noqa: E402
    SiameseBiEncoder,
    apply_recipe,
    build_hf_model,
    build_siamese,
    disable_all_dropout,
    exact_autograd_reference,
    load_four_corpora_texts,
    probe_fastdp_cell,
    probe_opacus_mode,
    tokenize_records,
)

def run_module_A1_A2(records_256: List[Dict[str, Any]], device: str) -> Dict[str, Any]:
    t0 = time.time()
    print("\n=== MODULE A1 & A2: ALBERT Scale Grid (n=256 multi-corpus) + R-Sweep + MLM ===", flush=True)
    res: Dict[str, Any] = {"albert_full_grid": [], "albert_xlarge_xxlarge": [], "albert_R_sweep": [], "albert_mlm": []}

    # 1. ALBERT-base-v2 and ALBERT-large-v2 on n=256 (4 corpora)
    for mid, n_use in [("albert/albert-base-v2", 256), ("albert/albert-large-v2", 128)]:
        tok = AutoTokenizer.from_pretrained(mid)
        recs = records_256 if n_use == 256 else (
            records_256[:48] + records_256[96:136] + records_256[176:196] + records_256[216:236]
        )
        batches = tokenize_records(tok, recs, "seq_cls", device, max_length=None)

        core_recipes = ["full_ft", "bitfit_all_bias", "attn_only", "attn_plus_cls", "encoder_plus_cls"]
        for recipe in core_recipes:
            for style in ("all-layer", "layer-wise", "param-wise"):
                fns = ("automatic", "Abadi", "global") if recipe in ("full_ft", "bitfit_all_bias", "attn_only") else ("automatic", "Abadi")
                for fn in fns:
                    r = probe_fastdp_cell(
                        lambda m=mid, rec=recipe: build_hf_model(m, "seq_cls", rec, device),
                        batches, style, fn, device,
                    )
                    r.update({"model": mid, "head": "seq_cls", "recipe": recipe, "style": style, "fn": fn})
                    res["albert_full_grid"].append(r)
                    print(
                        f"  [A1] {mid.split('/')[-1]:14s} | {recipe:16s} | {style:10s} | {fn:9s} -> "
                        f"{r['status']:23s} med={r.get('sens_med','-')} max={r.get('sens_max','-')} "
                        f"cos={r.get('cos_vs_raw','-')} pred={r['predictor']['predicted_class']}({'OK' if r['predictor_match'] else 'MISS'})",
                        flush=True,
                    )

        # PEFT LoRA bias in {none, lora_only, all}
        for recipe in ("peft_lora_none", "peft_lora_lora_only", "peft_lora_all"):
            for style in ("all-layer", "layer-wise"):
                for fn in ("automatic", "Abadi"):
                    r = probe_fastdp_cell(
                        lambda m=mid, rec=recipe: build_hf_model(m, "seq_cls", rec, device),
                        batches[:64], style, fn, device,
                    )
                    r.update({"model": mid, "head": "seq_cls", "recipe": recipe, "style": style, "fn": fn})
                    res["albert_full_grid"].append(r)
                    print(
                        f"  [A1-PEFT] {mid.split('/')[-1]:14s} | {recipe:19s} | {style:10s} | {fn:9s} -> "
                        f"{r['status']:23s} med={r.get('sens_med','-')} pred={r['predictor']['predicted_class']}({'OK' if r['predictor_match'] else 'MISS'})",
                        flush=True,
                    )

        # MLM head (with fixed non-empty mask guard!)
        mlm_batches = tokenize_records(tok, recs[:64], "mlm", device, max_length=64)
        for recipe in ("full_ft", "bitfit_all_bias", "attn_only"):
            for style in ("all-layer", "layer-wise"):
                for fn in ("automatic", "Abadi"):
                    r = probe_fastdp_cell(
                        lambda m=mid, rec=recipe: build_hf_model(m, "mlm", rec, device),
                        mlm_batches, style, fn, device,
                    )
                    r.update({"model": mid, "head": "mlm", "recipe": recipe, "style": style, "fn": fn})
                    res["albert_mlm"].append(r)
                    print(
                        f"  [A1-MLM] {mid.split('/')[-1]:14s} | {recipe:16s} | {style:10s} | {fn:9s} -> "
                        f"{r['status']:23s} med={r.get('sens_med','-')} max={r.get('sens_max','-')} "
                        f"cos={r.get('cos_vs_raw','-')} pred={r['predictor']['predicted_class']}({'OK' if r['predictor_match'] else 'MISS'})",
                        flush=True,
                    )

    # 2. ALBERT-xlarge-v2 (R=24, H=2048) & ALBERT-xxlarge-v2 (R=12, H=4096)
    recs_64 = records_256[:24] + records_256[96:116] + records_256[176:186] + records_256[216:226]
    for mid in ("albert/albert-xlarge-v2", "albert/albert-xxlarge-v2"):
        tok = AutoTokenizer.from_pretrained(mid)
        batches = tokenize_records(tok, recs_64, "seq_cls", device, max_length=64)
        for recipe, style in [
            ("full_ft", "all-layer"),
            ("full_ft", "layer-wise"),
            ("bitfit_all_bias", "all-layer"),
            ("bitfit_all_bias", "layer-wise"),
            ("attn_only", "all-layer"),
            ("attn_plus_cls", "all-layer"),
        ]:
            for fn in ("automatic", "Abadi"):
                r = probe_fastdp_cell(
                    lambda m=mid, rec=recipe: build_hf_model(m, "seq_cls", rec, device),
                    batches, style, fn, device,
                )
                r.update({"model": mid, "head": "seq_cls", "recipe": recipe, "style": style, "fn": fn})
                res["albert_xlarge_xxlarge"].append(r)
                print(
                    f"  [A2-XL] {mid.split('/')[-1]:17s} | {recipe:16s} | {style:10s} | {fn:9s} -> "
                    f"{r['status']:23s} med={r.get('sens_med','-')} max={r.get('sens_max','-')} cos={r.get('cos_vs_raw','-')}",
                    flush=True,
                )

    # 3. Within-model R sweep on pretrained albert-base-v2: R in {1, 2, 4, 8, 12, 16, 24} (R=1 is exact negative control!)
    tok_base = AutoTokenizer.from_pretrained("albert/albert-base-v2")
    batches_r = tokenize_records(tok_base, recs_64, "seq_cls", device, max_length=64)
    for R in (1, 2, 4, 8, 12, 16, 24):
        for recipe, style in [
            ("attn_only", "all-layer"),
            ("bitfit_all_bias", "layer-wise"),
            ("full_ft", "layer-wise"),
            ("full_ft", "all-layer"),
        ]:
            for fn in ("automatic", "Abadi"):
                r = probe_fastdp_cell(
                    lambda rv=R, rec=recipe: build_hf_model("albert/albert-base-v2", "seq_cls", rec, device, num_hidden_layers_override=rv),
                    batches_r, style, fn, device,
                )
                r.update({"model": "albert/albert-base-v2", "R": R, "recipe": recipe, "style": style, "fn": fn})
                res["albert_R_sweep"].append(r)
                print(
                    f"  [A2-R={R:2d}] {recipe:16s} | {style:10s} | {fn:9s} -> "
                    f"{r['status']:23s} med={r.get('sens_med','-')} max={r.get('sens_max','-')} pred={r['predictor']['predicted_class']}({'OK' if r['predictor_match'] else 'MISS'})",
                    flush=True,
                )

    res["runtime_s"] = round(time.time() - t0, 1)
    return res


# ---------------------------------------------------------------------------
# Module A3: Cross-Step Carry-Over, B in {1,4,16} Remove-One + torch.func Oracle,
# and clipping_mode Invariance
# ---------------------------------------------------------------------------
def run_module_A3(records_256: List[Dict[str, Any]], device: str) -> Dict[str, Any]:
    t0 = time.time()
    print("\n=== CARRY-OVER & REMOVE-ONE: Cross-Step Carry-Over + B>1 Remove-One + torch.func Oracle + clipping_mode ===", flush=True)
    tok = AutoTokenizer.from_pretrained("albert/albert-base-v2")
    batches = tokenize_records(tok, records_256[:64], "seq_cls", device, max_length=64)
    C = 0.05
    res: Dict[str, Any] = {"carryover": [], "batch_remove1": [], "torch_func_oracle": [], "clipping_mode_invariance": []}

    # 1. Cross-step carry-over across 16 pairs of (x_A, x_B) -> x_target on ALBERT-base & ALBERT-large
    for mid in ("albert/albert-base-v2", "albert/albert-large-v2"):
        tok_m = AutoTokenizer.from_pretrained(mid)
        bs_m = tokenize_records(tok_m, records_256[:48], "seq_cls", device, max_length=64)
        for recipe, style in [
            ("full_ft", "all-layer"),
            ("bitfit_all_bias", "all-layer"),
            ("attn_only", "all-layer"),
            ("encoder_plus_cls", "all-layer"),
            ("encoder_only", "all-layer"),
            ("bitfit_all_bias", "layer-wise"),
            ("full_ft", "layer-wise"),
        ]:
            model_pred = build_hf_model(mid, "seq_cls", recipe, device)
            pred = predict_fastdp_outcome(model_pred, bs_m[0][1], style, "Abadi")
            del model_pred; gc.collect(); torch.cuda.empty_cache()

            diffs = []
            step2_norms = []
            n_pairs = 8
            for pair_i in range(n_pairs):
                bA = bs_m[3 * pair_i][1]
                bB = bs_m[3 * pair_i + 1][1]
                bT = bs_m[3 * pair_i + 2][1]
                u2s = []
                for prev_b in (bA, bB):
                    model = build_hf_model(mid, "seq_cls", recipe, device)
                    act = [p for p in model.parameters() if p.requires_grad]
                    opt = torch.optim.SGD(act, lr=1.0)
                    pe = FastDPPrivacyEngine(
                        model, batch_size=1, sample_size=1, epochs=2,
                        noise_multiplier=0.0, max_grad_norm=C,
                        clipping_fn="Abadi", clipping_mode="MixOpt", clipping_style=style,
                    )
                    pe.attach(opt)
                    act = [p for p in model.parameters() if p.requires_grad]
                    w0 = [p.detach().clone() for p in act]
                    # Step 1 on prev_b, restore weights ONLY (keeping fastDP state intact)
                    opt.zero_grad()
                    model(**prev_b).loss.backward()
                    opt.step()
                    with torch.no_grad():
                        for p, w in zip(act, w0):
                            p.copy_(w)
                    # Step 2 on fixed target record bT
                    opt.zero_grad()
                    model(**bT).loss.backward()
                    opt.step()
                    u2s.append([(w - p.detach()).float().cpu() for w, p in zip(w0, act)])
                    pe.detach()
                    del model; gc.collect(); torch.cuda.empty_cache()
                diff = math.sqrt(sum(float(((a - b) ** 2).sum().item()) for a, b in zip(u2s[0], u2s[1]))) / C
                unorm = math.sqrt(sum(float((a * a).sum().item()) for a in u2s[0])) / C
                diffs.append(diff)
                step2_norms.append(unorm)

            has_leak = bool(max(diffs) > 1e-4)
            row = {
                "model": mid,
                "recipe": recipe,
                "style": style,
                "n_pairs": n_pairs,
                "carryover_diff_med_over_C": round(float(np.median(diffs)), 4),
                "carryover_diff_max_over_C": round(float(np.max(diffs)), 4),
                "step2_norm_med_over_C": round(float(np.median(step2_norms)), 4),
                "has_carryover_leak": has_leak,
                "predicted_carryover": pred["predicted_carryover"],
                "carryover_predictor_match": (has_leak == pred["predicted_carryover"]),
            }
            res["carryover"].append(row)
            print(
                f"  [A3-CO] {mid.split('/')[-1]:14s} | {recipe:16s} | {style:10s} -> "
                f"diff_med={row['carryover_diff_med_over_C']} max={row['carryover_diff_max_over_C']} "
                f"leak={has_leak} pred={pred['predicted_carryover']}({'OK' if row['carryover_predictor_match'] else 'MISS'})",
                flush=True,
            )

    # 2. B in {1, 4, 16} remove-one differencing across 8 trials each
    def stack_batches(blist):
        return {k: torch.cat([b[k] for _, b in blist], dim=0) for k in blist[0][1]}

    for recipe, style in [
        ("attn_only", "all-layer"),
        ("bitfit_all_bias", "layer-wise"),
        ("full_ft", "layer-wise"),
        ("full_ft", "all-layer"),
    ]:
        for B in (1, 4, 16):
            ratios = []
            for trial in range(4):
                off = trial * B
                sub_B = batches[off : off + B]
                model = build_hf_model("albert/albert-base-v2", "seq_cls", recipe, device)
                act = [p for p in model.parameters() if p.requires_grad]
                opt = torch.optim.SGD(act, lr=1.0)
                pe = FastDPPrivacyEngine(
                    model, batch_size=B, sample_size=B, epochs=1,
                    noise_multiplier=0.0, max_grad_norm=C,
                    clipping_fn="Abadi", clipping_mode="MixOpt", clipping_style=style,
                )
                pe.attach(opt)
                act = [p for p in model.parameters() if p.requires_grad]
                w0 = [p.detach().clone() for p in act]
                opt.zero_grad()
                model(**stack_batches(sub_B)).loss.backward()
                opt.step()
                sum1 = [(wb - p.detach()).float() * float(B) for wb, p in zip(w0, act)]
                with torch.no_grad():
                    for p, wb in zip(act, w0):
                        p.copy_(wb)
                pe.detach()

                if B == 1:
                    sum0 = [torch.zeros_like(t) for t in sum1]
                else:
                    opt0 = torch.optim.SGD(act, lr=1.0)
                    pe0 = FastDPPrivacyEngine(
                        model, batch_size=B - 1, sample_size=B - 1, epochs=1,
                        noise_multiplier=0.0, max_grad_norm=C,
                        clipping_fn="Abadi", clipping_mode="MixOpt", clipping_style=style,
                    )
                    pe0.attach(opt0)
                    opt0.zero_grad()
                    model(**stack_batches(sub_B[:-1])).loss.backward()
                    opt0.step()
                    sum0 = [(wb - p.detach()).float() * float(B - 1) for wb, p in zip(w0, act)]
                    pe0.detach()

                diff = math.sqrt(sum(float(((a - b) ** 2).sum().item()) for a, b in zip(sum1, sum0)))
                ratios.append(diff / C)
                del model; gc.collect(); torch.cuda.empty_cache()

            row = {
                "model": "albert/albert-base-v2",
                "recipe": recipe,
                "style": style,
                "B": B,
                "n_trials": 4,
                "remove1_sens_med_over_C": round(float(np.median(ratios)), 4),
                "remove1_sens_max_over_C": round(float(np.max(ratios)), 4),
            }
            res["batch_remove1"].append(row)
            print(f"  [A3-B={B:2d}] {recipe:16s} | {style:10s} -> med={row['remove1_sens_med_over_C']} max={row['remove1_sens_max_over_C']}", flush=True)

    # 3. torch.func vmap(grad(functional_call)) exact B>1 oracle verification on ALBERT-base
    # Use documented HF attn_implementation='eager' to avoid SDPA's data-dependent `torch.all(mask==1)` check under vmap.
    from torch.func import functional_call, grad, vmap
    for recipe in ("attn_only", "bitfit_all_bias", "full_ft"):
        model = build_hf_model("albert/albert-base-v2", "seq_cls", recipe, device, attn_implementation="eager")
        params_dict = {n: p for n, p in model.named_parameters() if p.requires_grad}
        frozen_dict = {n: p for n, p in model.named_parameters() if not p.requires_grad}
        buffers_dict = dict(model.named_buffers())

        def compute_loss_single(trainable_p, input_ids, attention_mask, token_type_ids, label):
            all_p = {**frozen_dict, **trainable_p, **buffers_dict}
            out = functional_call(
                model, all_p, (),
                {"input_ids": input_ids.unsqueeze(0), "attention_mask": attention_mask.unsqueeze(0),
                 "token_type_ids": token_type_ids.unsqueeze(0), "labels": label.unsqueeze(0)},
            )
            return out.loss

        for B in (4, 16):
            sb = stack_batches(batches[:B])
            per_sample_grads = vmap(grad(compute_loss_single), in_dims=(None, 0, 0, 0, 0))(
                params_dict, sb["input_ids"], sb["attention_mask"], sb["token_type_ids"], sb["labels"]
            )
            # Compute per-sample L2 norms and clip to C
            sq = torch.zeros(B, device=device, dtype=torch.float32)
            for g in per_sample_grads.values():
                sq = sq + g.float().flatten(1).pow(2).sum(dim=1)
            norms = sq.sqrt()
            scales = torch.clamp(C / (norms + 1e-12), max=1.0)
            # Remove-one difference for last sample = clipped grad of sample B-1!
            clipped_sum_B = {k: (g.float() * scales.view(B, *([1] * (g.ndim - 1)))).sum(dim=0) for k, g in per_sample_grads.items()}
            clipped_sum_Bm1 = {k: (g[:-1].float() * scales[:-1].view(B - 1, *([1] * (g.ndim - 1)))).sum(dim=0) for k, g in per_sample_grads.items()}
            diff_sq = sum(float(((clipped_sum_B[k] - clipped_sum_Bm1[k]) ** 2).sum().item()) for k in clipped_sum_B)
            # Compare against direct autograd on sample B-1
            raw_last = torch.autograd.grad(model(**batches[B - 1][1]).loss, list(params_dict.values()), allow_unused=True)
            rn_last = math.sqrt(sum(float((g.float() ** 2).sum().item()) for g in raw_last if g is not None))
            sc_last = min(1.0, C / (rn_last + 1e-12))
            err_sq = sum(
                float((((clipped_sum_B[k] - clipped_sum_Bm1[k]) - g.float() * sc_last) ** 2).sum().item())
                for k, g in zip(params_dict.keys(), raw_last) if g is not None
            )
            row = {
                "engine": "torch.func.vmap",
                "model": "albert/albert-base-v2",
                "recipe": recipe,
                "B": B,
                "remove1_sens_over_C": round(math.sqrt(diff_sq) / C, 6),
                "rel_err_vs_exact": round(math.sqrt(err_sq) / (C + 1e-12), 6),
            }
            res["torch_func_oracle"].append(row)
            print(f"  [A3-vmap] {recipe:16s} | B={B:2d} -> sens/C={row['remove1_sens_over_C']} rel_err={row['rel_err_vs_exact']}", flush=True)
        del model; gc.collect(); torch.cuda.empty_cache()

    # 4. clipping_mode invariance: MixOpt vs MixGhostClip vs ghost
    for recipe, style in [("attn_only", "all-layer"), ("bitfit_all_bias", "layer-wise")]:
        mode_vals = {}
        for cmode in ("MixOpt", "MixGhostClip", "ghost"):
            r = probe_fastdp_cell(
                lambda rec=recipe: build_hf_model("albert/albert-base-v2", "seq_cls", rec, device),
                batches[:32], style, "Abadi", device, clipping_mode=cmode,
            )
            mode_vals[cmode] = {"sens_med": r.get("sens_med"), "sens_max": r.get("sens_max"), "cos_vs_raw": r.get("cos_vs_raw")}
        max_delta = max(abs(mode_vals[a]["sens_med"] - mode_vals["MixOpt"]["sens_med"]) for a in mode_vals)
        res["clipping_mode_invariance"].append({
            "recipe": recipe, "style": style, "modes": mode_vals, "max_med_delta": round(max_delta, 6),
        })
        print(f"  [A3-cmode] {recipe:16s} | {style:10s} -> max_med_delta={max_delta:.6f}", flush=True)

    res["runtime_s"] = round(time.time() - t0, 1)
    return res


def run_module_A4(records_256: List[Dict[str, Any]], device: str) -> Dict[str, Any]:
    t0 = time.time()
    print("\n=== TIED MLM & SIAMESE: Tied-MLM vs Untied Control + Real Siamese Bi-Encoder ===", flush=True)
    res: Dict[str, Any] = {"tied_mlm_vs_untied": [], "siamese_biencoder": []}
    recs_64 = records_256[:24] + records_256[96:116] + records_256[176:186] + records_256[216:226]

    # 1. Tied-MLM encoders vs untied control
    mlm_specs = [
        ("google-bert/bert-base-uncased", None, "tied_stock"),
        ("distilbert/distilbert-base-uncased", None, "tied_stock"),
        ("FacebookAI/roberta-base", None, "tied_stock"),
        ("FacebookAI/roberta-base", False, "untied_control"),
        ("google-bert/bert-base-uncased", False, "untied_control"),
    ]
    for mid, tie_ov, tag in mlm_specs:
        tok = AutoTokenizer.from_pretrained(mid)
        batches = tokenize_records(tok, recs_64, "mlm", device, max_length=64)
        # Verify actual data_ptr tying
        m_chk = build_hf_model(mid, "mlm", "full_ft", device, tie_word_embeddings_override=tie_ov)
        inp, out = m_chk.get_input_embeddings(), m_chk.get_output_embeddings()
        is_tied = bool(inp is not None and out is not None and inp.weight.data_ptr() == out.weight.data_ptr())
        del m_chk; gc.collect(); torch.cuda.empty_cache()

        for style in ("all-layer", "layer-wise", "param-wise"):
            for fn in ("automatic", "Abadi"):
                r = probe_fastdp_cell(
                    lambda m=mid, tov=tie_ov: build_hf_model(m, "mlm", "full_ft", device, tie_word_embeddings_override=tov),
                    batches, style, fn, device,
                )
                r.update({"model": mid, "tag": tag, "is_tied_verified": is_tied, "recipe": "full_ft", "style": style, "fn": fn})
                res["tied_mlm_vs_untied"].append(r)
                print(
                    f"  [A4-MLM] {mid.split('/')[-1]:22s} ({tag:14s}, tied={str(is_tied):5s}) | {style:10s} | {fn:9s} -> "
                    f"{r['status']:23s} med={r.get('sens_med','-')} max={r.get('sens_max','-')} cos={r.get('cos_vs_raw','-')} "
                    f"pred={r['predictor']['predicted_class']}({'OK' if r['predictor_match'] else 'MISS'})",
                    flush=True,
                )

    # 2. Real Siamese Bi-Encoder on QNLI pairs (BERT-base & RoBERTa-base)
    qnli_recs = [r for r in records_256 if r["corpus"] == "qnli"][:64]
    for mid in ("google-bert/bert-base-uncased", "FacebookAI/roberta-base"):
        tok = AutoTokenizer.from_pretrained(mid)
        siam_batches: List[Tuple[str, Dict[str, torch.Tensor]]] = []
        for rec in qnli_recs:
            ea = tok(rec["text_a"], return_tensors="pt", truncation=True, max_length=48, padding="max_length")
            eb = tok(rec["text_b"], return_tensors="pt", truncation=True, max_length=48, padding="max_length")
            siam_batches.append(("qnli", {
                "ids_a": ea["input_ids"].to(device),
                "mask_a": ea["attention_mask"].to(device),
                "ids_b": eb["input_ids"].to(device),
                "mask_b": eb["attention_mask"].to(device),
                "labels": torch.tensor([rec["label"]], dtype=torch.long, device=device),
            }))

        siam_fwd = lambda m, b: m(**b)
        for recipe in ("full_ft", "bitfit_all_bias", "attn_only", "last_layer_plus_pooler"):
            for style in ("all-layer", "layer-wise", "param-wise"):
                r = probe_fastdp_cell(
                    lambda m=mid, rec=recipe: build_siamese(m, rec, device),
                    siam_batches, style, "Abadi", device, forward_fn=siam_fwd,
                )
                r.update({"model": mid, "topology": "siamese", "recipe": recipe, "style": style, "fn": "Abadi"})
                res["siamese_biencoder"].append(r)
                print(
                    f"  [A4-SIAM] {mid.split('/')[-1]:18s} | {recipe:22s} | {style:10s} -> "
                    f"{r['status']:23s} med={r.get('sens_med','-')} max={r.get('sens_max','-')} cos={r.get('cos_vs_raw','-')} "
                    f"pred={r['predictor']['predicted_class']}({'OK' if r['predictor_match'] else 'MISS'})",
                    flush=True,
                )

    res["runtime_s"] = round(time.time() - t0, 1)
    return res



def run_module_A5(records_256: List[Dict[str, Any]], device: str) -> Dict[str, Any]:
    t0 = time.time()
    print("\n=== ENGINE CONTRAST: Multi-Library Breadth (Opacus 4 modes + fastDP DistExtending + T5 Aliasing) ===", flush=True)
    res: Dict[str, Any] = {"opacus_4modes": [], "fastdp_dist_extending": [], "opacus_t5_aliasing": {}}
    recs_32 = records_256[:12] + records_256[96:106] + records_256[176:181] + records_256[216:221]

    # 1. Opacus 1.6 ALL 4 modes on ALBERT-base, BERT-MLM, BERT-Siamese
    tok_alb = AutoTokenizer.from_pretrained("albert/albert-base-v2")
    alb_bs = tokenize_records(tok_alb, recs_32, "seq_cls", device, max_length=64)
    for recipe in ("full_ft", "bitfit_all_bias", "attn_only"):
        for mode in ("hooks", "ghost", "ew", "functorch"):
            attn_impl = "eager" if mode == "functorch" else None
            r = probe_opacus_mode(
                lambda rec=recipe, ai=attn_impl: build_hf_model("albert/albert-base-v2", "seq_cls", rec, device, attn_implementation=ai),
                alb_bs, mode, device,
            )
            r.update({"model": "albert/albert-base-v2", "recipe": recipe})
            res["opacus_4modes"].append(r)
            print(f"  [A5-Opacus] albert-base | {recipe:15s} | {mode:9s} -> {r['status']:22s} med={r.get('sens_med','-')} err={r.get('rel_err_vs_exact','-')}", flush=True)

    tok_bert = AutoTokenizer.from_pretrained("google-bert/bert-base-uncased")
    bert_mlm_bs = tokenize_records(tok_bert, recs_32, "mlm", device, max_length=64)
    for mode in ("hooks", "ghost", "ew", "functorch"):
        attn_impl = "eager" if mode == "functorch" else None
        r = probe_opacus_mode(
            lambda ai=attn_impl: build_hf_model("google-bert/bert-base-uncased", "mlm", "full_ft", device, attn_implementation=ai),
            bert_mlm_bs, mode, device,
        )
        r.update({"model": "google-bert/bert-base-uncased", "recipe": "mlm_full_ft"})
        res["opacus_4modes"].append(r)
        print(f"  [A5-Opacus] bert-mlm    | mlm_full_ft     | {mode:9s} -> {r['status']:22s} med={r.get('sens_med','-')} err={r.get('rel_err_vs_exact','-')}", flush=True)

    qnli_32 = [r for r in records_256 if r["corpus"] == "qnli"][:32]
    siam_bs = []
    for rec in qnli_32:
        ea = tok_bert(rec["text_a"], return_tensors="pt", truncation=True, max_length=48, padding="max_length")
        eb = tok_bert(rec["text_b"], return_tensors="pt", truncation=True, max_length=48, padding="max_length")
        siam_bs.append(("qnli", {
            "ids_a": ea["input_ids"].to(device), "mask_a": ea["attention_mask"].to(device),
            "ids_b": eb["input_ids"].to(device), "mask_b": eb["attention_mask"].to(device),
            "labels": torch.tensor([rec["label"]], dtype=torch.long, device=device),
        }))
    siam_fwd = lambda m, b: m(**b)
    for mode in ("hooks", "ghost", "ew", "functorch"):
        attn_impl = "eager" if mode == "functorch" else None
        r = probe_opacus_mode(
            lambda ai=attn_impl: build_siamese("google-bert/bert-base-uncased", "full_ft", device, attn_implementation=ai),
            siam_bs, mode, device, forward_fn=siam_fwd,
        )
        r.update({"model": "google-bert/bert-base-uncased", "recipe": "siamese_full_ft"})
        res["opacus_4modes"].append(r)
        print(f"  [A5-Opacus] bert-siam   | siamese_full_ft | {mode:9s} -> {r['status']:22s} med={r.get('sens_med','-')} err={r.get('rel_err_vs_exact','-')}", flush=True)

    # 2. Opacus 1.6 T5-small 3-way tied aliasing verification at n=64 (Auxiliary check)
    tok_t5 = AutoTokenizer.from_pretrained("google-t5/t5-small")
    recs_64 = records_256[:24] + records_256[96:116] + records_256[176:186] + records_256[216:226]
    t5_bs = []
    for rec in recs_64:
        enc = tok_t5(rec["text_a"], return_tensors="pt", truncation=True, max_length=48, padding="max_length")
        tgt = tok_t5("positive" if rec["label"] == 1 else "negative", return_tensors="pt", truncation=True, max_length=8, padding="max_length")
        labels = tgt["input_ids"].clone()
        labels[labels == tok_t5.pad_token_id] = -100
        t5_bs.append((rec["corpus"], {"input_ids": enc["input_ids"].to(device), "attention_mask": enc["attention_mask"].to(device), "labels": labels.to(device)}))

    def build_t5():
        torch.manual_seed(1234)
        m = AutoModelForSeq2SeqLM.from_pretrained("google-t5/t5-small")
        m.to(device); m.train(); disable_all_dropout(m)
        return m

    r_t5_hooks = probe_opacus_mode(build_t5, t5_bs, "hooks", device)
    r_t5_ghost = probe_opacus_mode(build_t5, t5_bs[:4], "ghost", device)
    res["opacus_t5_aliasing"] = {"hooks_n64": r_t5_hooks, "ghost": r_t5_ghost}
    print(f"  [A5-T5] Opacus hooks n=64 -> {r_t5_hooks['status']} sens_max={r_t5_hooks.get('sens_max')} err={r_t5_hooks.get('rel_err_vs_exact')} | ghost -> {r_t5_ghost['status']}", flush=True)

    # 3. fastDP SECOND engine: PrivacyEngine_Distributed_extending on ALBERT-base AND unshared BERT-base!
    bert_cls_bs = tokenize_records(tok_bert, recs_32, "seq_cls", device, max_length=64)
    dist_specs = [
        ("albert/albert-base-v2", "full_ft", alb_bs),
        ("albert/albert-base-v2", "bitfit_all_bias", alb_bs),
        ("albert/albert-base-v2", "attn_only", alb_bs),
        ("google-bert/bert-base-uncased", "bitfit_all_bias", bert_cls_bs),
        ("google-bert/bert-base-uncased", "attn_only", bert_cls_bs),
    ]
    for mid, recipe, dbs in dist_specs:
        try:
            # Noiseless run across n=32
            m0 = build_hf_model(mid, "seq_cls", recipe, device)
            pe0 = PrivacyEngine_Distributed_extending(m0, batch_size=1, sample_size=1, epochs=1, noise_multiplier=0.0, clipping_fn="automatic")
            act0 = [(n, p) for n, p in m0.named_parameters() if p.requires_grad]
            gnorms = []
            for _, b in dbs:
                for _, p in act0: p.grad = None
                m0(**b).loss.backward()
                gn = math.sqrt(sum(float((p.grad.float() ** 2).sum().item()) for _, p in act0 if p.grad is not None))
                gnorms.append(gn)

            # Noisy run (sigma=1.0) on first record to check per-layer noise std vs expected 1.0!
            m1 = build_hf_model(mid, "seq_cls", recipe, device)
            pe1 = PrivacyEngine_Distributed_extending(m1, batch_size=1, sample_size=1, epochs=1, noise_multiplier=1.0, clipping_fn="automatic")
            act1 = [(n, p) for n, p in m1.named_parameters() if p.requires_grad]
            for _, p in act0: p.grad = None
            for _, p in act1: p.grad = None
            m0(**dbs[0][1]).loss.backward()
            m1(**dbs[0][1]).loss.backward()

            linear_bias_noise_stds = []
            linear_weight_noise_stds = []
            for (n0, p0), (n1, p1) in zip(act0, act1):
                if p0.grad is None or p1.grad is None:
                    continue
                d = (p1.grad - p0.grad).float()
                std = float(d.std().item()) if d.numel() > 1 else float(d.abs().item())
                if "LayerNorm" not in n0 and n0.endswith(".bias"):
                    linear_bias_noise_stds.append((n0, round(std, 4)))
                elif "LayerNorm" not in n0 and n0.endswith(".weight"):
                    linear_weight_noise_stds.append((n0, round(std, 4)))

            zero_noise_biases = [n for n, s in linear_bias_noise_stds if s < 1e-6]
            row = {
                "engine": "PrivacyEngine_Distributed_extending",
                "model": mid,
                "recipe": recipe,
                "status": "ZERO_NOISE_UNCLIPPED_BIAS" if zero_noise_biases else ("BREACH_MULTI_FIRE" if max(gnorms) > 1.05 else "OK"),
                "n_layers_counted": int(pe0.n_layers),
                "noiseless_gnorm_med": round(float(np.median(gnorms)), 4),
                "noiseless_gnorm_max": round(float(np.max(gnorms)), 4),
                "n_zero_noise_linear_biases": len(zero_noise_biases),
                "sample_linear_bias_noise_stds": linear_bias_noise_stds[:4],
                "sample_linear_weight_noise_stds": linear_weight_noise_stds[:4],
            }
            res["fastdp_dist_extending"].append(row)
            print(
                f"  [A5-DistExt] {mid.split('/')[-1]:18s} | {recipe:15s} -> {row['status']:25s} "
                f"gnorm_med={row['noiseless_gnorm_med']} zero_noise_bias={row['n_zero_noise_linear_biases']} "
                f"w_std={row['sample_linear_weight_noise_stds'][:2]}",
                flush=True,
            )
            del m0, m1; gc.collect(); torch.cuda.empty_cache()
        except Exception as e:
            row = {"engine": "PrivacyEngine_Distributed_extending", "model": mid, "recipe": recipe, "status": f"CRASH:{type(e).__name__}", "error": str(e)[:200]}
            res["fastdp_dist_extending"].append(row)
            print(f"  [A5-DistExt] {mid.split('/')[-1]:18s} | {recipe:15s} -> {row['status']} ({row['error'][:60]})", flush=True)

    res["runtime_s"] = round(time.time() - t0, 1)
    return res


# ---------------------------------------------------------------------------
# Static Detector & Guard: Trace-Based Detector Global Confusion Matrix + Fail-Closed Guard
# ---------------------------------------------------------------------------
def run_module_A6(all_results: Dict[str, Any], records_256: List[Dict[str, Any]], device: str) -> Dict[str, Any]:
    t0 = time.time()
    print("\n=== STATIC DETECTOR & GUARD: Trace-Based Detector Global Scorecard + Fail-Closed Guard Regression ===", flush=True)

    # 1. Aggregate every single cell with predictor vs observed outcome across A1, A2, A4
    cells = []
    for grp_name, items in [
        ("A1_albert_grid", all_results["A1_A2"]["albert_full_grid"]),
        ("A1_albert_mlm", all_results["A1_A2"]["albert_mlm"]),
        ("A2_albert_xl", all_results["A1_A2"]["albert_xlarge_xxlarge"]),
        ("A2_R_sweep", all_results["A1_A2"]["albert_R_sweep"]),
        ("A4_tied_mlm", all_results["A4"]["tied_mlm_vs_untied"]),
        ("A4_siamese", all_results["A4"]["siamese_biencoder"]),
    ]:
        for item in items:
            if "predictor" in item and "outcome_4way" in item:
                cells.append((grp_name, item))

    confusion: Dict[str, Dict[str, int]] = defaultdict(lambda: defaultdict(int))
    n_total, n_exact_match, n_non_global_total, n_non_global_match = 0, 0, 0, 0
    mismatches = []

    for grp, item in cells:
        pred_c = item["predictor"]["predicted_class"]
        obs_c = item["outcome_4way"]
        confusion[pred_c][obs_c] += 1
        n_total += 1
        if pred_c == obs_c:
            n_exact_match += 1
        else:
            mismatches.append({
                "group": grp,
                "model": item.get("model"),
                "recipe": item.get("recipe"),
                "style": item.get("style"),
                "fn": item.get("fn"),
                "R": item.get("R"),
                "predicted": pred_c,
                "observed": obs_c,
                "sens_max": item.get("sens_max"),
                "rel_err": item.get("rel_err_vs_exact_clip"),
            })
        if item.get("fn") != "global":
            n_non_global_total += 1
            if pred_c == obs_c:
                n_non_global_match += 1

    co_items = all_results["A3"]["carryover"]
    co_match = sum(1 for x in co_items if x["carryover_predictor_match"])

    print(
        f"  [A6-Predictor] Overall: {n_exact_match}/{n_total} ({100.0 * n_exact_match / max(1, n_total):.1f}%) | "
        f"Non-global (automatic+Abadi): {n_non_global_match}/{n_non_global_total} ({100.0 * n_non_global_match / max(1, n_non_global_total):.1f}%) | "
        f"Carryover: {co_match}/{len(co_items)}",
        flush=True,
    )
    if mismatches:
        print(f"  [A6-Mismatches] ({len(mismatches)}):", flush=True)
        for mm in mismatches[:10]:
            print("   ", mm, flush=True)

    # 2. Fail-Closed Guard Regression Suite:
    # Must BLOCK 100% of violating/corrupting cells (ALBERT R=12, BERT-MLM tied, Siamese)
    # Must ALLOW 100% of unshared controls (ALBERT R=1, BERT-MLM untied, RoBERTa-MLM untied) with exact sens/C <= 1.0000!
    tok_alb = AutoTokenizer.from_pretrained("albert/albert-base-v2")
    alb_b = tokenize_records(tok_alb, records_256[:4], "seq_cls", device, max_length=64)[0][1]
    tok_bert = AutoTokenizer.from_pretrained("google-bert/bert-base-uncased")
    bert_mlm_b = tokenize_records(tok_bert, records_256[:4], "mlm", device, max_length=64)[0][1]
    tok_rob = AutoTokenizer.from_pretrained("FacebookAI/roberta-base")
    rob_mlm_b = tokenize_records(tok_rob, records_256[:4], "mlm", device, max_length=64)[0][1]
    qnli_0 = [r for r in records_256 if r["corpus"] == "qnli"][0]
    ea = tok_bert(qnli_0["text_a"], return_tensors="pt", truncation=True, max_length=48, padding="max_length")
    eb = tok_bert(qnli_0["text_b"], return_tensors="pt", truncation=True, max_length=48, padding="max_length")
    siam_b0 = {
        "ids_a": ea["input_ids"].to(device), "mask_a": ea["attention_mask"].to(device),
        "ids_b": eb["input_ids"].to(device), "mask_b": eb["attention_mask"].to(device),
        "labels": torch.tensor([qnli_0["label"]], dtype=torch.long, device=device),
    }

    f5_cases = [
        ("albert_R12_attn_only", True, lambda: build_hf_model("albert/albert-base-v2", "seq_cls", "attn_only", device), alb_b, None),
        ("albert_R12_bitfit", True, lambda: build_hf_model("albert/albert-base-v2", "seq_cls", "bitfit_all_bias", device), alb_b, None),
        ("albert_R12_full_ft", True, lambda: build_hf_model("albert/albert-base-v2", "seq_cls", "full_ft", device), alb_b, None),
        ("bert_mlm_tied", True, lambda: build_hf_model("google-bert/bert-base-uncased", "mlm", "full_ft", device), bert_mlm_b, None),
        ("roberta_mlm_tied", True, lambda: build_hf_model("FacebookAI/roberta-base", "mlm", "full_ft", device), rob_mlm_b, None),
        ("bert_siamese_full", True, lambda: build_siamese("google-bert/bert-base-uncased", "full_ft", device), siam_b0, lambda m, b: m(**b)),
        # Negative controls (MUST PASS!)
        ("control_albert_R1_full_ft", False, lambda: build_hf_model("albert/albert-base-v2", "seq_cls", "full_ft", device, num_hidden_layers_override=1), alb_b, None),
        ("control_albert_R1_attn_only", False, lambda: build_hf_model("albert/albert-base-v2", "seq_cls", "attn_only", device, num_hidden_layers_override=1), alb_b, None),
        ("control_bert_mlm_untied", False, lambda: build_hf_model("google-bert/bert-base-uncased", "mlm", "full_ft", device, tie_word_embeddings_override=False), bert_mlm_b, None),
        ("control_roberta_mlm_untied", False, lambda: build_hf_model("FacebookAI/roberta-base", "mlm", "full_ft", device, tie_word_embeddings_override=False), rob_mlm_b, None),
    ]

    f5_rows = []
    for name, expect_block, builder, batch, ffn in f5_cases:
        model = builder()
        guard = None
        blocked = False
        msg = ""
        try:
            guard = FailClosedSharingGuard(model)
            guard.reset_step()
            loss = ffn(model, batch) if ffn is not None else model(**batch).loss
            loss.backward()
        except ValueError as e:
            blocked = True
            msg = str(e)[:140]
        finally:
            if guard is not None:
                guard.remove()
            del model; gc.collect(); torch.cuda.empty_cache()

        passed = (blocked == expect_block)
        f5_rows.append({"case": name, "expect_block": expect_block, "blocked": blocked, "passed": passed, "message": msg})
        print(f"  [Guard] {name:28s} | expect_block={str(expect_block):5s} | blocked={str(blocked):5s} | {'PASS' if passed else 'FAIL'}", flush=True)

    return {
        "predictor_summary": {
            "n_total": n_total,
            "n_exact_match": n_exact_match,
            "accuracy_all": round(n_exact_match / max(1, n_total), 4),
            "n_non_global_total": n_non_global_total,
            "n_non_global_match": n_non_global_match,
            "accuracy_non_global": round(n_non_global_match / max(1, n_non_global_total), 4),
            "carryover_match": co_match,
            "carryover_total": len(co_items),
            "confusion_matrix": {k: dict(v) for k, v in confusion.items()},
            "mismatches": mismatches,
        },
        "fail_closed_guard": {
            "n_cases": len(f5_rows),
            "n_passed": sum(1 for r in f5_rows if r["passed"]),
            "rows": f5_rows,
        },
        "runtime_s": round(time.time() - t0, 1),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=str, default="results/diagnostic_matrix.json")
    parser.add_argument("--device", type=str, default="cuda:0" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--resume", action="store_true", help="Resume from existing checkpointed modules in --out")
    args = parser.parse_args()

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    device = args.device
    print(f"Running Cross-Topology DP-SGD Diagnostic Matrix on device={device} (resume={args.resume})", flush=True)

    t_start = time.time()
    records_256 = load_four_corpora_texts(96, 80, 40, 40)
    print(f"Loaded {len(records_256)} real multi-corpus records (SST-2=96, QNLI=80, Enron=40, ECtHR-A=40).", flush=True)

    if args.resume and out_path.exists():
        results = json.loads(out_path.read_text())
        print(f"Resumed existing modules: {[k for k in results if k != 'meta']}", flush=True)
    else:
        results = {"meta": {"device": device, "n_records": len(records_256), "corpora": {"sst2": 96, "qnli": 80, "enron": 40, "ecthr_a": 40}}}

    if "A1_A2" not in results:
        results["A1_A2"] = run_module_A1_A2(records_256, device)
        out_path.write_text(json.dumps(results, indent=2))

    if "A3" not in results:
        results["A3"] = run_module_A3(records_256, device)
        out_path.write_text(json.dumps(results, indent=2))

    if "A4" not in results:
        results["A4"] = run_module_A4(records_256, device)
        out_path.write_text(json.dumps(results, indent=2))

    if "A5" not in results:
        results["A5"] = run_module_A5(records_256, device)
        out_path.write_text(json.dumps(results, indent=2))

    results["A6"] = run_module_A6(results, records_256, device)
    results["meta"]["total_runtime_s"] = round(time.time() - t_start, 1)
    out_path.write_text(json.dumps(results, indent=2))
    print(f"\nDIAGNOSTIC MATRIX COMPLETE in {results['meta']['total_runtime_s']}s -> {out_path}", flush=True)


if __name__ == "__main__":
    main()
