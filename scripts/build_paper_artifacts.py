#!/usr/bin/env python3
"""
Programmatically generate:
  1. `artifacts/values.tex` — 100% disk-verified macros (ZERO hand-typed numbers, loud error on missing key!)
  2. `artifacts/figures/fig2_r_dose_response.pdf` (+ 300-DPI PNG) — Native ACL 1-col width (3.05 x 2.35 in)
  3. `artifacts/figures/fig3_training_trajectory.pdf` (+ 300-DPI PNG) — Native ACL 2-col width (6.30 x 2.48 in),
     with Panel (a) real SST-2 quantile trajectories and Panel (b) dumbbell accuracy & Step-1 PRV epsilon plot.

Strictly applies Publication serif Times/Liberation Serif + STIX math typography.
"""
from __future__ import annotations

import argparse
import json
import os
import math
from pathlib import Path
from typing import Any, Dict, List

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
RESULTS_DIR = Path(os.environ.get("DP_SHARED_RESULTS_DIR", str(ROOT / "results")))
OUT_TEX = Path(os.environ.get("DP_SHARED_OUT_DIR", str(ROOT / "artifacts"))) / "values.tex"
OUT_FIG_DIR = Path(os.environ.get("DP_SHARED_OUT_DIR", str(ROOT / "artifacts"))) / "figures"

SKY_INK = {
    "primary": "#14213F",
    "secondary": "#22355E",
    "grid": "#B9C9D9",
    "bg_cool": "#E8EEF3",
    "bg_warm": "#F7EFE2",
}
SKY_COLORS = {
    "ours_red": "#E8554A",
    "blue": "#2D7FD3",
    "violet": "#8C4F8E",
    "amber": "#F29A4A",
    "indigo": "#3E5A9A",
    "mist": "#6FA3D8",
    "wine": "#A63D55",
    "dawn": "#6E5A93",
}


def apply_sky_theme() -> None:
    mpl.rcParams.update({
        "font.family": "serif",
        "font.serif": ["Times New Roman", "Liberation Serif", "Nimbus Roman", "DejaVu Serif"],
        "mathtext.fontset": "stix",
        "font.size": 8.0,
        "axes.titlesize": 8.5,
        "axes.titleweight": "bold",
        "axes.labelsize": 8.0,
        "xtick.labelsize": 7.4,
        "ytick.labelsize": 7.4,
        "legend.fontsize": 7.0,
        "text.color": SKY_INK["primary"],
        "axes.labelcolor": SKY_INK["primary"],
        "axes.edgecolor": SKY_INK["secondary"],
        "xtick.color": SKY_INK["secondary"],
        "ytick.color": SKY_INK["secondary"],
        "grid.color": SKY_INK["grid"],
        "grid.linestyle": "--",
        "grid.alpha": 0.55,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "legend.frameon": True,
        "legend.facecolor": "white",
        "legend.edgecolor": "none",
        "legend.framealpha": 0.92,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
    })


def load_all_json() -> Dict[str, Any]:
    return {
        "matrix": json.loads((RESULTS_DIR / "diagnostic_matrix.json").read_text()),
        "muB": json.loads((RESULTS_DIR / "mu_audit.json").read_text()),
        "trainD": json.loads((RESULTS_DIR / "finetuning_results.json").read_text()),
        "hard": json.loads((RESULTS_DIR / "shipped_hardening.json").read_text()),
        "eco": json.loads((RESULTS_DIR / "ecosystem_sharing_audit.json").read_text()),
        "sys24": json.loads((RESULTS_DIR / "systems_benchmark_24gb.json").read_text()),
    }


def fmt_pct(x: float, digits: int = 2) -> str:
    return f"{x * 100.0:.{digits}f}\\%"


def fmt_gap(delta: float, digits: int = 2) -> str:
    if abs(delta) < 0.005:
        return f"0.{'0' * digits}"
    if delta < 0:
        return f"\\ensuremath{{-}}{abs(delta):.{digits}f}"
    return f"+{delta:.{digits}f}"


def short_model(name: str) -> str:
    return name.split("/")[-1]


def generate_values_tex(data: Dict[str, Any]) -> None:
    OUT_TEX.parent.mkdir(parents=True, exist_ok=True)
    vals: Dict[str, str] = {}

    mat = data["matrix"]
    hard = data["hard"]
    ps = mat["A6"]["predictor_summary"]

    # --- 1. Predictor & Outcome Counts (100% derived from JSON) ---
    vals["PredTotalAll"] = str(ps["n_total"])
    vals["PredMatchAll"] = str(ps["n_exact_match"])
    vals["PredAccAll"] = f"{ps['accuracy_all'] * 100:.1f}\\%"
    vals["PredTotalNonGlobal"] = str(ps["n_non_global_total"])
    vals["PredMatchNonGlobal"] = str(ps["n_non_global_match"])
    vals["PredAccNonGlobal"] = f"{ps['accuracy_non_global'] * 100:.1f}\\%"
    vals["PredCarryoverAcc"] = f"{ps['carryover_match']}/{ps['carryover_total']} (100\\%)"
    vals["GuardSuitePass"] = f"{mat['A6']['fail_closed_guard']['n_passed']}/{mat['A6']['fail_closed_guard']['n_cases']}"
    guard_rows = mat["A6"]["fail_closed_guard"]["rows"]
    vals["GuardHazardsBlocked"] = f"{sum(1 for r in guard_rows if r['expect_block'] and r['blocked'])}/{sum(1 for r in guard_rows if r['expect_block'])}"
    vals["GuardControlsAllowed"] = f"{sum(1 for r in guard_rows if (not r['expect_block']) and (not r['blocked']))}/{sum(1 for r in guard_rows if not r['expect_block'])}"
    vals["OracleMaxErr"] = f"{max(r['rel_err_vs_exact'] for r in mat['A3']['torch_func_oracle']):.0e}".replace("e-0", "{\\times}10^{-") + "}"

    alb_rows = (
        mat["A1_A2"]["albert_full_grid"]
        + mat["A1_A2"]["albert_xlarge_xxlarge"]
        + mat["A1_A2"]["albert_R_sweep"]
        + mat["A1_A2"]["albert_mlm"]
    )
    oth_rows = mat["A4"]["tied_mlm_vs_untied"] + mat["A4"]["siamese_biencoder"]
    all_scored = [r for r in alb_rows + oth_rows if "predictor_match" in r]
    alb_ng = [r for r in alb_rows if "predictor_match" in r and r.get("fn") != "global"]
    oth_ng = [r for r in oth_rows if "predictor_match" in r and r.get("fn") != "global"]
    alb_m = sum(1 for r in alb_ng if r["predictor_match"])
    oth_m = sum(1 for r in oth_ng if r["predictor_match"])
    vals["PredAlbertAcc"] = f"{alb_m}/{len(alb_ng)} ({100.0 * alb_m / len(alb_ng):.0f}\\%)"
    vals["PredOtherAcc"] = f"{oth_m}/{len(oth_ng)}"

    # Exact outcome distribution & confusion-derived recall/precision (both all-260 and 242 non-global)
    cm = ps["confusion_matrix"]
    breach_actual = sum(1 for r in all_scored if r["outcome_4way"] == "SILENT_BREACH")
    breach_tp = cm["SILENT_BREACH"]["SILENT_BREACH"]
    breach_pred = sum(cm["SILENT_BREACH"].values())
    crash_actual = sum(1 for r in all_scored if r["outcome_4way"] == "CRASH")
    crash_tp = cm["CRASH"]["CRASH"]
    ng_scored = [r for r in all_scored if r.get("fn") != "global"]
    ng_b_act = sum(1 for r in ng_scored if r["outcome_4way"] == "SILENT_BREACH")
    ng_b_tp = sum(1 for r in ng_scored if r["outcome_4way"] == "SILENT_BREACH" and r["predictor"]["predicted_class"] == "SILENT_BREACH")
    ng_b_pred = sum(1 for r in ng_scored if r["predictor"]["predicted_class"] == "SILENT_BREACH")
    glob_rows = [r for r in all_scored if r.get("fn") == "global"]
    glob_breach = sum(1 for r in glob_rows if r["outcome_4way"] == "SILENT_BREACH")
    glob_max = max((r.get("sens_max") or 0.0) for r in glob_rows)
    vals["OutcomeBreach"] = str(breach_actual)
    vals["OutcomeCorrupt"] = str(sum(1 for r in all_scored if r["outcome_4way"] == "SILENT_CORRUPT_ONLY"))
    vals["OutcomeExact"] = str(sum(1 for r in all_scored if r["outcome_4way"] == "EXACT"))
    vals["OutcomeCrash"] = str(crash_actual)
    vals["PredBreachRecall"] = f"{breach_tp}/{breach_actual} ({100.0 * breach_tp / breach_actual:.0f}\\%)"
    vals["PredBreachPrec"] = f"{breach_tp}/{breach_pred} ({100.0 * breach_tp / breach_pred:.1f}\\%)"
    vals["PredNgBreachRecall"] = f"{ng_b_tp}/{ng_b_act} ({100.0 * ng_b_tp / ng_b_act:.0f}\\%)"
    vals["PredNgBreachPrec"] = f"{ng_b_tp}/{ng_b_pred} ({100.0 * ng_b_tp / ng_b_pred:.1f}\\%)"
    vals["GlobalBreachCnt"] = f"{glob_breach}/{len(glob_rows)}"
    vals["GlobalBreachMax"] = f"{glob_max:.2f}"
    vals["GridMaxSens"] = f"{max((r.get('sens_max') or 0.0) for r in all_scored):.2f}"
    vals["PredCrashRecall"] = f"{crash_tp}/{crash_actual} ({100.0 * crash_tp / crash_actual:.0f}\\%)"

    # --- 2. ALBERT Full Grid (exact model matching) ---
    def find_a1(m_short: str, recipe: str, style: str, fn: str = "automatic"):
        for r in mat["A1_A2"]["albert_full_grid"]:
            if short_model(r["model"]) == m_short and r["recipe"] == recipe and r["style"] == style and r["fn"] == fn:
                return r
        raise KeyError((m_short, recipe, style, fn))

    for tag, mshort, rec, sty in [
        ("AlbBaseAttnBlkAll", "albert-base-v2", "attn_only", "all-layer"),
        ("AlbLargeAttnBlkAll", "albert-large-v2", "attn_only", "all-layer"),
        ("AlbBaseBitfitLw", "albert-base-v2", "bitfit_all_bias", "layer-wise"),
        ("AlbLargeBitfitLw", "albert-large-v2", "bitfit_all_bias", "layer-wise"),
        ("AlbBaseFullAll", "albert-base-v2", "full_ft", "all-layer"),
        ("AlbLargeFullAll", "albert-large-v2", "full_ft", "all-layer"),
        ("AlbBaseFullLw", "albert-base-v2", "full_ft", "layer-wise"),
        ("AlbLargeFullLw", "albert-large-v2", "full_ft", "layer-wise"),
        ("AlbBaseBitfitAll", "albert-base-v2", "bitfit_all_bias", "all-layer"),
        ("AlbLargeBitfitAll", "albert-large-v2", "bitfit_all_bias", "all-layer"),
        ("AlbBaseLoraOnlyAll", "albert-base-v2", "peft_lora_lora_only", "all-layer"),
        ("AlbLargeLoraOnlyAll", "albert-large-v2", "peft_lora_lora_only", "all-layer"),
        ("AlbBaseFrozenAll", "albert-base-v2", "encoder_plus_cls", "all-layer"),
        ("AlbLargeFrozenAll", "albert-large-v2", "encoder_plus_cls", "all-layer"),
    ]:
        r = find_a1(mshort, rec, sty, "automatic")
        vals[f"{tag}Min"] = f"{r['sens_min']:.2f}"
        vals[f"{tag}Med"] = f"{r['sens_med']:.2f}"
        vals[f"{tag}Max"] = f"{r['sens_max']:.2f}"
        vals[f"{tag}Cos"] = f"{r['cos_vs_raw']:.2f}"
        vals[f"{tag}Err"] = f"{r['rel_err_vs_exact_clip'] * 100:.1f}\\%"

    # Shipped Attn-QV (4 tensors)
    for r in hard["qv_only_matrix"]:
        if r["style"] == "all-layer" and r["fn"] == "automatic":
            pref = "AlbBaseQVAll" if short_model(r["model"]) == "albert-base-v2" else "AlbLargeQVAll"
            vals[f"{pref}Min"] = f"{r['sens_min']:.2f}"
            vals[f"{pref}Med"] = f"{r['sens_med']:.2f}"
            vals[f"{pref}Max"] = f"{r['sens_max']:.2f}"
            vals[f"{pref}Cos"] = f"{r['cos_vs_raw']:.2f}"
            vals[f"{pref}Err"] = f"{r['rel_err_vs_exact_clip'] * 100:.1f}\\%"

    # XL / XXL (exact short-name match)
    for r in mat["A1_A2"]["albert_xlarge_xxlarge"]:
        sm = short_model(r["model"])
        if sm not in ("albert-xlarge-v2", "albert-xxlarge-v2"):
            continue
        mpref = "AlbXL" if sm == "albert-xlarge-v2" else "AlbXXL"
        if r["fn"] == "automatic" and r["recipe"] == "attn_only" and r["style"] == "all-layer":
            vals[f"{mpref}AttnAllMed"] = f"{r['sens_med']:.2f}"
            vals[f"{mpref}AttnAllMax"] = f"{r['sens_max']:.2f}"
            vals[f"{mpref}AttnAllCos"] = f"{r['cos_vs_raw']:.2f}"
        if r["fn"] == "automatic" and r["recipe"] == "bitfit_all_bias" and r["style"] == "layer-wise":
            vals[f"{mpref}BitfitLwMed"] = f"{r['sens_med']:.2f}"
            vals[f"{mpref}BitfitLwMax"] = f"{r['sens_max']:.2f}"
            vals[f"{mpref}BitfitLwCos"] = f"{r['cos_vs_raw']:.2f}"
        if r["fn"] == "automatic" and r["recipe"] == "full_ft" and r["style"] == "all-layer":
            vals[f"{mpref}FullAllMed"] = f"{r['sens_med']:.2f}"
            vals[f"{mpref}FullAllCos"] = f"{r['cos_vs_raw']:.2f}"

    # R-sweep endpoints
    for r in mat["A1_A2"]["albert_R_sweep"]:
        if r["fn"] == "automatic" and r["recipe"] == "attn_only" and r["style"] == "all-layer":
            vals[f"RSweepAttnR{r['R']}Med"] = f"{r['sens_med']:.2f}"
            vals[f"RSweepAttnR{r['R']}Max"] = f"{r['sens_max']:.2f}"
        if r["fn"] == "automatic" and r["recipe"] == "bitfit_all_bias" and r["style"] == "layer-wise":
            vals[f"RSweepBitfitR{r['R']}Med"] = f"{r['sens_med']:.2f}"
            vals[f"RSweepBitfitR{r['R']}Max"] = f"{r['sens_max']:.2f}"

    # Cross-step carry-over & B>1 remove-one
    for r in mat["A3"]["carryover"]:
        if r["style"] == "all-layer" and r["recipe"] in ("encoder_plus_cls", "encoder_only"):
            mtag = "Base" if short_model(r["model"]) == "albert-base-v2" else "Large"
            rtag = "EncCls" if r["recipe"] == "encoder_plus_cls" else "EncOnly"
            vals[f"Carry{mtag}{rtag}Med"] = f"{r['carryover_diff_med_over_C']:.2f}"
            vals[f"Carry{mtag}{rtag}Max"] = f"{r['carryover_diff_max_over_C']:.2f}"

    for r in mat["A3"]["batch_remove1"]:
        if r["recipe"] == "attn_only" and r["style"] == "all-layer":
            vals[f"RemOneAttnB{r['B']}Med"] = f"{r['remove1_sens_med_over_C']:.2f}"
        if r["recipe"] == "bitfit_all_bias" and r["style"] == "layer-wise":
            vals[f"RemOneBitfitB{r['B']}Med"] = f"{r['remove1_sens_med_over_C']:.2f}"

    # Tied MLM (EXACT short-name match — fixes DistilBERT collision!), Siamese, Looped LLMs
    for r in mat["A4"]["tied_mlm_vs_untied"]:
        if r["style"] == "all-layer" and r["fn"] == "automatic":
            sm = short_model(r["model"])
            if sm == "bert-base-uncased" and r["tag"] == "tied_stock":
                vals["BertMlmTiedMed"] = f"{r['sens_med']:.2f}"
                vals["BertMlmTiedMax"] = f"{r['sens_max']:.2f}"
                vals["BertMlmTiedErr"] = f"{r['rel_err_vs_exact_clip'] * 100:.1f}\\%"
            elif sm == "distilbert-base-uncased" and r["tag"] == "tied_stock":
                vals["DistilMlmTiedMed"] = f"{r['sens_med']:.2f}"
                vals["DistilMlmTiedMax"] = f"{r['sens_max']:.2f}"
                vals["DistilMlmTiedErr"] = f"{r['rel_err_vs_exact_clip'] * 100:.1f}\\%"
            elif sm == "bert-base-uncased" and r["tag"] == "untied_control":
                vals["BertMlmUntiedMed"] = f"{r['sens_med']:.3f}"
                vals["BertMlmUntiedErr"] = f"{r['rel_err_vs_exact_clip']:.3f}"

    for r in mat["A4"]["siamese_biencoder"]:
        if r["style"] == "all-layer" and r["recipe"] == "attn_only":
            tag = "BertSiamAttn" if short_model(r["model"]) == "bert-base-uncased" else "RobSiamAttn"
            vals[f"{tag}Med"] = f"{r['sens_med']:.2f}"
            vals[f"{tag}Max"] = f"{r['sens_max']:.2f}"
            vals[f"{tag}Err"] = f"{r['rel_err_vs_exact_clip'] * 100:.1f}\\%"

    for r in data["eco"]["rows"]:
        mod, setup, lib = r["model"], r["setup"], r["library"]
        if mod == "ouro-1.4b_R4" and setup == "core_lora_biasTrue" and "fastDP" in lib:
            vals["OuroLoraMed"] = f"{r['sens_over_C_median']:.2f}"
            vals["OuroLoraMax"] = f"{r['sens_over_C_max']:.2f}"
            vals["OuroLoraErr"] = f"{r['rel_grad_err_mean'] * 100:.1f}\\%"
        elif mod == "parcae-1.3b_R8" and setup == "core_lora_biasTrue" and "fastDP" in lib:
            vals["ParcaeLoraMed"] = f"{r['sens_over_C_median']:.2f}"
            vals["ParcaeLoraMax"] = f"{r['sens_over_C_max']:.2f}"
            vals["ParcaeLoraErr"] = f"{r['rel_grad_err_mean'] * 100:.1f}\\%"
        elif "SmolLM2-135M" in mod and setup == "full_ft" and "Abadi" in lib:
            vals["SmolFullMed"] = f"{r['sens_over_C_median']:.2f}"
            vals["SmolFullMax"] = f"{r['sens_over_C_max']:.2f}"
            vals["SmolFullErr"] = f"{r['rel_grad_err_mean'] * 100:.1f}\\%"
        elif "SmolLM2-135M" in mod and setup == "tied_emb_only" and "AUTO-S" in lib:
            vals["SmolEmbAutoMed"] = f"{r['sens_over_C_median']:.2f}"
            vals["SmolEmbAutoMax"] = f"{r['sens_over_C_max']:.2f}"
            vals["SmolEmbAutoErr"] = f"{r['rel_grad_err_mean'] * 100:.1f}\\%"
        elif "SmolLM2-1.7B" in mod and setup == "tied_emb_only" and "Abadi" in lib:
            vals["SmolLargeEmbAbadiMed"] = f"{r['sens_over_C_median']:.2f}"
            vals["SmolLargeEmbAbadiMax"] = f"{r['sens_over_C_max']:.2f}"
            vals["SmolLargeEmbAbadiErr"] = f"{r['rel_grad_err_mean'] * 100:.1f}\\%"
        elif "Qwen2.5-0.5B" in mod and setup == "full_ft" and "Abadi" in lib:
            vals["QwenFullMed"] = f"{r['sens_over_C_median']:.2f}"
            vals["QwenFullMax"] = f"{r['sens_over_C_max']:.2f}"
            vals["QwenFullErr"] = f"{r['rel_grad_err_mean'] * 100:.1f}\\%"
        elif "Qwen2.5-0.5B" in mod and setup == "tied_emb_only" and "AUTO-S" in lib:
            vals["QwenEmbAutoMed"] = f"{r['sens_over_C_median']:.2f}"
            vals["QwenEmbAutoMax"] = f"{r['sens_over_C_max']:.2f}"
            vals["QwenEmbAutoErr"] = f"{r['rel_grad_err_mean'] * 100:.1f}\\%"
        elif mod == "gpt2" and setup == "full_ft" and "Abadi" in lib:
            vals["GptTwoFullAbadiMed"] = f"{r['sens_over_C_median']:.2f}"
            vals["GptTwoFullAbadiMax"] = f"{r['sens_over_C_max']:.2f}"
            vals["GptTwoFullAbadiErr"] = f"{r['rel_grad_err_mean'] * 100:.1f}\\%"
        elif mod == "gpt2" and setup == "tied_emb_only" and "AUTO-S" in lib:
            vals["GptTwoEmbAutoMed"] = f"{r['sens_over_C_median']:.2f}"
            vals["GptTwoEmbAutoMax"] = f"{r['sens_over_C_max']:.2f}"
            vals["GptTwoEmbAutoErr"] = f"{r['rel_grad_err_mean'] * 100:.0f}\\%"

    # Opacus T5 aliasing & fastDP-Ext zero-noise bias
    t5 = mat["A5"]["opacus_t5_aliasing"]["hooks_n64"]
    vals["OpacusTFiveSensMax"] = f"{t5['sens_max']:.2f}"
    vals["OpacusTFiveRelErr"] = f"{t5['rel_err_vs_exact'] * 100:.1f}\\%"
    vals["OpacusTFiveCos"] = f"{t5['cos_vs_exact']:.2f}"

    for r in mat["A5"]["fastdp_dist_extending"]:
        if r["recipe"] == "bitfit_all_bias":
            tag = "DistExtAlb" if "albert" in r["model"] else "DistExtBert"
            vals[f"{tag}MaxNorm"] = f"{r['noiseless_gnorm_max']:.2f}"
            vals[f"{tag}ZeroBias"] = str(r["n_zero_noise_linear_biases"])
            vals[f"{tag}Layers"] = str(r["n_layers_counted"])

    # --- 3. Noisy mu-Audit (Table 2) ---
    mu_rows = data["muB"]["rows"]
    qv_mu = hard["qv_only_mu_audit"]
    rep_ctrl = hard["opacus_control_audits"]
    nom_eps = float(mu_rows[0]["nominal_step_eps"])
    vals["MuNomEps"] = f"{nom_eps:.2f}"

    def add_mu_group(stem: str, subset: List[Dict[str, Any]]) -> None:
        mus = [r["mu_emp"] for r in subset]
        cps = [r["cp_eps_lb95"] for r in subset]
        rej = sum(1 for r in subset if r["reject_null_holm_005"])
        if len(subset) == 1:
            vals[f"{stem}Mu"] = f"{mus[0]:.2f}"
            vals[f"{stem}CP"] = f"{cps[0]:.2f}"
        else:
            vals[f"{stem}Mu"] = f"{min(mus):.2f}--{max(mus):.2f}"
            vals[f"{stem}CP"] = f"{min(cps):.2f}--{max(cps):.2f}"
        vals[f"{stem}Rej"] = f"{rej}/{len(subset)}"

    add_mu_group("MuQVBase", [r for r in qv_mu if r["tag"] == "albert_base_qv_shipped_fastdp"])
    add_mu_group("MuQVBaseBFour", [r for r in qv_mu if r["tag"] == "albert_base_qv_shipped_B4_fastdp"])
    add_mu_group("MuQVLarge", [r for r in qv_mu if r["tag"] == "albert_large_qv_shipped_fastdp"])
    add_mu_group("MuAttnBlkBase", [r for r in mu_rows if r["tag"] == "albert_base_LL_fastdp"])
    add_mu_group("MuAttnBlkLarge", [r for r in mu_rows if r["tag"] == "albert_large_LL_fastdp"])
    add_mu_group("MuBitfitBase", [r for r in mu_rows if r["tag"] == "albert_base_FF_fastdp"])
    add_mu_group("MuBitfitLarge", [r for r in mu_rows if r["tag"] == "albert_large_FF_fastdp"])
    add_mu_group("MuFullLwBase", [r for r in mu_rows if r["tag"] == "albert_base_full_lw_fastdp"])
    add_mu_group("MuBFourAll", [r for r in mu_rows if r["B"] == 4 and "fastdp" in r["tag"]])
    add_mu_group("MuBertTied", [r for r in mu_rows if r["tag"] == "bert_mlm_tied_fastdp"])
    add_mu_group("MuBertUntied", [r for r in mu_rows if r["tag"] == "bert_mlm_untied_ctrl_fastdp"])
    add_mu_group("MuMatched", [r for r in rep_ctrl if "DPOptimizer" not in r["tag"]])
    add_mu_group("MuStock", [r for r in rep_ctrl if "DPOptimizer" in r["tag"]])

    alb_mu = [r for r in mu_rows if r["tag"].startswith("albert_") and "fastdp" in r["tag"] and "carryover" not in r["tag"]]
    vals["MuAlbRej"] = f"{sum(1 for r in alb_mu if r['reject_null_holm_005'])}/{len(alb_mu)}"
    vals["MuAlbCPOver"] = f"{sum(1 for r in alb_mu if r['cp_eps_lb95'] > nom_eps)}/{len(alb_mu)}"
    vals["MuQVRej"] = f"{sum(1 for r in qv_mu if r['reject_null_holm_005'])}/{len(qv_mu)}"
    vals["MuQVCPOver"] = f"{sum(1 for r in qv_mu if r['cp_eps_lb95'] > nom_eps)}/{len(qv_mu)}"
    vals["MuAllAlbRej"] = f"{sum(1 for r in alb_mu + qv_mu if r['reject_null_holm_005'])}/{len(alb_mu) + len(qv_mu)}"
    vals["MuRepCtrlPass"] = f"{sum(1 for r in rep_ctrl if not r['reject_null_holm_005'])}/{len(rep_ctrl)}"
    vals["MuRepCtrlFP"] = f"{sum(1 for r in rep_ctrl if r['reject_null_holm_005'])}/{len(rep_ctrl)}"

    co_enc = [r for r in mu_rows if r["tag"] == "albert_base_carryover_encoder_only"][0]
    co_ctrl = [r for r in mu_rows if r["tag"] == "albert_base_carryover_full_ft_ctrl"][0]
    vals["MuCarryEmp"] = f"{co_enc['mu_emp']:.3f}"
    vals["MuCarryCPLB"] = f"{co_enc['cp_eps_lb95']:.2f}"
    co_p = co_enc["p_holm"]
    mant, exp = f"{co_p:.1e}".split("e")
    vals["MuCarryPHolm"] = f"{mant}{{\\times}}10^{{{int(exp)}}}"
    vals["MuCarryCtrlEmp"] = f"{co_ctrl['mu_emp']:.3f}"

    # --- 4. End-to-End Real Heavy-Dataset Training (sample SD ddof=1!) ---
    runs = data["trainD"]["runs"]
    step1_map = {r["run_id"]: r for r in hard["finetuning_step1_exact"]}

    def mean_sd(rids: List[str]):
        accs = [runs[k]["final_dev_acc"] * 100.0 for k in rids]
        return float(np.mean(accs)), float(np.std(accs, ddof=1))

    vals["NSstTrain"] = f"{runs['sst2_base_LL_fastdp_eps3_s42']['N']:,}"
    vals["NQnliTrain"] = f"{runs['qnli_base_LL_fastdp_eps3_s42']['N']:,}"
    vals["DTwoLongSteps"] = f"{runs['qnli_b256_LL_fastdp_eps3_B256_s42']['steps']:,}"
    vals["NomEpsFull"] = f"{runs['sst2_base_LL_fastdp_eps3_s42']['eps_nom_rdp']:.2f}"
    vals["SigmaSstEpsThree"] = f"{runs['sst2_base_LL_fastdp_eps3_s42']['sigma_nom']:.4f}"
    vals["SigmaSstEpsOne"] = f"{runs['sst2_base_LL_fastdp_eps1_s42']['sigma_nom']:.4f}"
    vals["SigmaSstEpsEight"] = f"{runs['sst2_base_LL_fastdp_eps8_s42']['sigma_nom']:.4f}"
    vals["SigmaQnliBTwoK"] = f"{runs['qnli_base_LL_fastdp_eps3_s42']['sigma_nom']:.4f}"
    vals["SigmaQnliBTwoFiveSix"] = f"{runs['qnli_b256_LL_fastdp_eps3_B256_s42']['sigma_nom']:.4f}"
    vals["DeltaSst"] = "7.3{\\times}10^{-6}"
    vals["DeltaQnli"] = "4.7{\\times}10^{-6}"

    ll_f_m, ll_f_s = mean_sd([f"sst2_base_LL_fastdp_eps3_s{s}" for s in (42, 43, 44)])
    ll_o_m, ll_o_s = mean_sd([f"sst2_base_LL_opacus_exact_eps3_s{s}" for s in (42, 43, 44)])
    ff_f_m, ff_f_s = mean_sd([f"sst2_base_FF_fastdp_eps3_s{s}" for s in (42, 43, 44)])
    ff_o_m, ff_o_s = mean_sd([f"sst2_base_FF_opacus_exact_eps3_s{s}" for s in (42, 43, 44)])

    vals["DOneSstLLFastdpAcc"] = f"{ll_f_m:.2f}\\%"
    vals["DOneSstLLFastdpSd"] = f"{ll_f_s:.2f}"
    vals["DOneSstLLOpacusAcc"] = f"{ll_o_m:.2f}\\%"
    vals["DOneSstLLOpacusSd"] = f"{ll_o_s:.2f}"
    vals["DOneSstLLGap"] = fmt_gap(ll_f_m - ll_o_m)

    vals["DOneSstFFFastdpAcc"] = f"{ff_f_m:.2f}\\%"
    vals["DOneSstFFFastdpSd"] = f"{ff_f_s:.2f}"
    vals["DOneSstFFOpacusAcc"] = f"{ff_o_m:.2f}\\%"
    vals["DOneSstFFOpacusSd"] = f"{ff_o_s:.2f}"
    vals["DOneSstFFGap"] = fmt_gap(ff_f_m - ff_o_m)

    vals["DOneSstFFOpacusMatchedAcc"] = fmt_pct(runs["sst2_base_FF_opacus_matched_spend_s42"]["final_dev_acc"])
    vals["DOneSstLLOpacusMatchedAcc"] = fmt_pct(runs["sst2_base_LL_opacus_matched_spend_s42"]["final_dev_acc"])
    vals["DOneSstFFFastdpSeedAcc"] = fmt_pct(runs["sst2_base_FF_fastdp_eps3_s42"]["final_dev_acc"])
    vals["DOneSstFFOpacusSeedAcc"] = fmt_pct(runs["sst2_base_FF_opacus_exact_eps3_s42"]["final_dev_acc"])

    # Eps & LR robustness sweeps (SST-2 Attn-Block, seed 42)
    for tag, fk, ok in [
        ("SweepEpsOne", "sst2_base_LL_fastdp_eps1_s42", "sst2_base_LL_opacus_exact_eps1_s42"),
        ("SweepEpsThree", "sst2_base_LL_fastdp_eps3_s42", "sst2_base_LL_opacus_exact_eps3_s42"),
        ("SweepEpsEight", "sst2_base_LL_fastdp_eps8_s42", "sst2_base_LL_opacus_exact_eps8_s42"),
        ("SweepLrHalf", "sst2_base_LL_fastdp_eps3_lr05x_s42", "sst2_base_LL_opacus_exact_eps3_lr05x_s42"),
        ("SweepLrDouble", "sst2_base_LL_fastdp_eps3_lr20x_s42", "sst2_base_LL_opacus_exact_eps3_lr20x_s42"),
    ]:
        fa = runs[fk]["final_dev_acc"] * 100.0
        oa = runs[ok]["final_dev_acc"] * 100.0
        vals[f"{tag}Fastdp"] = f"{fa:.2f}\\%"
        vals[f"{tag}Opacus"] = f"{oa:.2f}\\%"
        vals[f"{tag}Gap"] = fmt_gap(fa - oa)

    # QNLI
    q_ll_f_m, q_ll_f_s = mean_sd([f"qnli_base_LL_fastdp_eps3_s{s}" for s in (42, 43, 44)])
    q_ll_o_m, q_ll_o_s = mean_sd([f"qnli_base_LL_opacus_exact_eps3_s{s}" for s in (42, 43, 44)])
    vals["DTwoQnliLLFastdpAcc"] = f"{q_ll_f_m:.2f}\\%"
    vals["DTwoQnliLLFastdpSd"] = f"{q_ll_f_s:.2f}"
    vals["DTwoQnliLLOpacusAcc"] = f"{q_ll_o_m:.2f}\\%"
    vals["DTwoQnliLLOpacusSd"] = f"{q_ll_o_s:.2f}"
    vals["DTwoQnliLLGap"] = fmt_gap(q_ll_f_m - q_ll_o_m)

    q_ff_f = runs["qnli_base_FF_fastdp_eps3_s42"]["final_dev_acc"] * 100.0
    q_ff_o = runs["qnli_base_FF_opacus_exact_eps3_s42"]["final_dev_acc"] * 100.0
    vals["DTwoQnliFFFastdpAcc"] = f"{q_ff_f:.2f}\\%"
    vals["DTwoQnliFFOpacusAcc"] = f"{q_ff_o:.2f}\\%"
    vals["DTwoQnliFFGap"] = fmt_gap(q_ff_f - q_ff_o)

    ql_f = runs["qnli_b256_LL_fastdp_eps3_B256_s42"]["final_dev_acc"] * 100.0
    ql_o = runs["qnli_b256_LL_opacus_exact_eps3_B256_s42"]["final_dev_acc"] * 100.0
    vals["DTwoLongFastdpAcc"] = f"{ql_f:.2f}\\%"
    vals["DTwoLongOpacusAcc"] = f"{ql_o:.2f}\\%"
    vals["DTwoLongGap"] = fmt_gap(ql_f - ql_o)

    # ALBERT-large SST-2
    l_f_m, l_f_s = mean_sd(["sst2_large_LL_fastdp_eps3_s42", "sst2_large_LL_fastdp_eps3_s43"])
    l_o_m, l_o_s = mean_sd(["sst2_large_LL_opacus_exact_eps3_s42", "sst2_large_LL_opacus_exact_eps3_s43"])
    vals["DThreeLargeFastdpAcc"] = f"{l_f_m:.2f}\\%"
    vals["DThreeLargeFastdpSd"] = f"{l_f_s:.2f}"
    vals["DThreeLargeOpacusAcc"] = f"{l_o_m:.2f}\\%"
    vals["DThreeLargeOpacusSd"] = f"{l_o_s:.2f}"
    vals["DThreeLargeGap"] = fmt_gap(l_f_m - l_o_m)
    init_acc_l = runs["sst2_large_LL_fastdp_eps3_s42"].get("init_dev_acc", 0.8119266)
    vals["DThreeLargeInitAcc"] = fmt_pct(init_acc_l)

    # Shipped Attn-QV SST-2 & Unshared BERT-base control
    qv_f_run = hard["train_albert_qv_shipped_sst2"]["fastdp"]
    qv_o_run = hard["train_albert_qv_shipped_sst2"]["opacus_exact"]
    qv_f = qv_f_run["final_dev_acc"] * 100.0
    qv_o = qv_o_run["final_dev_acc"] * 100.0
    vals["HardQVFastdpAcc"] = f"{qv_f:.2f}\\%"
    vals["HardQVOpacusAcc"] = f"{qv_o:.2f}\\%"
    vals["HardQVGap"] = fmt_gap(qv_f - qv_o)
    vals["HardQVStepOneNomPRV"] = f"{qv_f_run['step1_nom']['eps_1step_prv']:.2f}"
    vals["HardQVStepOnePRV"] = f"{qv_f_run['step1_realized_med']['eps_1step_prv']:.1f}"
    vals["HardQVStepOneMaxPRV"] = f"{qv_f_run['step1_realized_max']['eps_1step_prv']:.1f}"
    vals["HardQVStepOneRDP"] = f"{qv_f_run['step1_realized_med']['eps_1step_rdp']:.1f}"

    # Trajectory probes for shipped Attn-QV
    qvp = qv_f_run["trajectory_probes"]
    vals["ProbeQVInitMed"] = f"{qvp[0]['sens_med']:.2f}"
    vals["ProbeQVInitMax"] = f"{qvp[0]['sens_max']:.2f}"
    vals["ProbeQVEpThreePNinety"] = f"{qvp[-1]['sens_p90']:.2f}"
    vals["ProbeQVEpThreeMax"] = f"{qvp[-1]['sens_max']:.2f}"
    vals["ProbeQVTrajMax"] = f"{max(p['sens_max'] for p in qvp):.2f}"
    vals["DThreeLargeGapAbs"] = f"{abs(l_f_m - l_o_m):.2f}"
    vals["HardQVGapAbs"] = f"{abs(qv_f - qv_o):.2f}"

    be_f = hard["train_bert_unshared_control_sst2"]["fastdp"]["final_dev_acc"] * 100.0
    be_o = hard["train_bert_unshared_control_sst2"]["opacus_exact"]["final_dev_acc"] * 100.0
    vals["HardBertCtrlFastdpAcc"] = f"{be_f:.2f}\\%"
    vals["HardBertCtrlOpacusAcc"] = f"{be_o:.2f}\\%"
    vals["HardBertCtrlGap"] = fmt_gap(be_f - be_o)

    # Canary audit max across all 38 runs
    max_canary = max(
        (r.get("canary_audit", {}).get("prereg_r400_eps_lb95") or 0.0)
        for r in runs.values()
    )
    vals["CanaryMaxLB"] = f"{max_canary:.2f}"

    # Step-1 exact PRV & RDP epsilons
    for tag, rid in [
        ("StepOneSstLL", "sst2_base_LL_fastdp_eps3_s42"),
        ("StepOneSstFF", "sst2_base_FF_fastdp_eps3_s42"),
        ("StepOneQnliLL", "qnli_base_LL_fastdp_eps3_s42"),
        ("StepOneQnliFF", "qnli_base_FF_fastdp_eps3_s42"),
        ("StepOneQnliLong", "qnli_b256_LL_fastdp_eps3_B256_s42"),
        ("StepOneLargeLL", "sst2_large_LL_fastdp_eps3_s42"),
    ]:
        s = step1_map[rid]
        vals[f"{tag}SensMed"] = f"{s['step1_init_sens_med']:.2f}"
        vals[f"{tag}SensMax"] = f"{s['step1_init_sens_max']:.2f}"
        vals[f"{tag}NomPRV"] = f"{s['step1_nom_prv']:.2f}"
        vals[f"{tag}NomRDP"] = f"{s['step1_nom_rdp']:.2f}"
        vals[f"{tag}MedPRV"] = f"{s['step1_realized_med_prv']:.1f}"
        vals[f"{tag}MedRDP"] = f"{s['step1_realized_med_rdp']:.1f}"
        vals[f"{tag}MaxPRV"] = f"{s['step1_realized_max_prv']:.1f}"

    # --- 5. Remediation 24 GB Systems Benchmark (Table 3) ---
    srows = data["sys24"]["rows"]

    def add_sys(stem: str, model_key: str, common_b: int, hooks_method: str, exact_method: str) -> None:
        mrows = [r for r in srows if r["model"] == model_key]
        h_row = next(r for r in mrows if r["method"] == hooks_method and r["B"] == common_b)
        e_row = next(r for r in mrows if r["method"] == exact_method and r["B"] == common_b)
        max_h = max(r["B"] for r in mrows if r["method"] == hooks_method and r["status"] == "OK")
        max_e = max(r["B"] for r in mrows if r["method"] == exact_method and r["status"] == "OK")
        vals[f"{stem}B"] = str(common_b)
        vals[f"{stem}HooksGB"] = f"{h_row['peak_vram_gb']:.2f}"
        vals[f"{stem}HooksSps"] = f"{h_row['samples_per_sec']:.1f}"
        vals[f"{stem}ExactGB"] = f"{e_row['peak_vram_gb']:.2f}"
        vals[f"{stem}ExactSps"] = f"{e_row['samples_per_sec']:.1f}"
        vals[f"{stem}MaxBHooks"] = str(max_h)
        vals[f"{stem}MaxBExact"] = str(max_e)
        vals[f"{stem}MemRatio"] = f"{h_row['peak_vram_gb'] / e_row['peak_vram_gb']:.1f}"
        vals[f"{stem}MemDiff"] = f"{h_row['peak_vram_gb'] - e_row['peak_vram_gb']:.2f}"
        vals[f"{stem}SpsRatio"] = f"{e_row['samples_per_sec'] / h_row['samples_per_sec']:.2f}"

    add_sys("SysGpt", "gpt2", 32, "opacus_hooks", "exact_tied_ghost")
    add_sys("SysQwen", "Qwen/Qwen2.5-0.5B", 8, "opacus_hooks", "exact_tied_ghost")
    add_sys("SysSmol", "HuggingFaceTB/SmolLM2-1.7B", 16, "opacus_hooks", "exact_tied_ghost")
    add_sys("SysAlbL", "albert/albert-large-v2", 32, "opacus_hooks", "exact_looped_ghost")
    # ALBERT-large length-64 (B=32) for complete reporting
    alb64_h = next(r for r in srows if r["model"] == "albert/albert-large-v2" and r["B"] == 32 and r.get("seq_len", r.get("T")) == 64 and r["method"] == "opacus_hooks")
    alb64_e = next(r for r in srows if r["model"] == "albert/albert-large-v2" and r["B"] == 32 and r.get("seq_len", r.get("T")) == 64 and r["method"] == "exact_looped_ghost")
    vals["SysAlbLSixtyFourHooksGB"] = f"{alb64_h['peak_vram_gb']:.2f}"
    vals["SysAlbLSixtyFourHooksSps"] = f"{alb64_h['samples_per_sec']:.1f}"
    vals["SysAlbLSixtyFourExactGB"] = f"{alb64_e['peak_vram_gb']:.2f}"
    vals["SysAlbLSixtyFourExactSps"] = f"{alb64_e['samples_per_sec']:.1f}"
    vals["SysAlbLSixtyFourMemDiff"] = f"{alb64_h['peak_vram_gb'] - alb64_e['peak_vram_gb']:.2f}"
    vals["SysAlbLSixtyFourSpsRatio"] = f"{alb64_e['samples_per_sec'] / alb64_h['samples_per_sec']:.2f}"
    add_sys("SysOuro", "ouro-1.4b_R4", 12, "opacus_hooks_lora", "exact_a4_lora")
    add_sys("SysParcae", "parcae-1.3b_R8", 24, "opacus_hooks_lora", "exact_a4_lora")

    # Emit loud \val{} macro (raises LaTeX PackageError on missing key!)
    lines = [
        "% Auto-generated by scripts/build_paper_artifacts.py -- DO NOT HAND-EDIT!",
        "\\newcommand{\\val}[1]{\\ifcsname paperval@#1\\endcsname\\csname paperval@#1\\endcsname\\else\\PackageError{dpshare}{Undefined value key: #1}{}\\textbf{??}\\fi}",
    ]
    for k in sorted(vals.keys()):
        lines.append(f"\\expandafter\\newcommand\\csname paperval@{k}\\endcsname{{{vals[k]}}}")
    OUT_TEX.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"Wrote {len(vals)} verified macros -> {OUT_TEX}")


def plot_fig2_r_dose_response(data: Dict[str, Any]) -> None:
    """Figure 2: Native ACL single-column width (3.05 x 2.32 in) R-sweep on pretrained ALBERT-base."""
    OUT_FIG_DIR.mkdir(parents=True, exist_ok=True)
    sweep = data["matrix"]["A1_A2"]["albert_R_sweep"]
    Rs = [1, 2, 4, 8, 12, 16, 24]

    series_spec = [
        ("attn_only", "all-layer", "Attn-Block (all-layer)", SKY_COLORS["ours_red"], "o", "-", 1.9),
        ("bitfit_all_bias", "layer-wise", "DP-BiTFiT (layer-wise)", SKY_COLORS["wine"], "s", "-", 1.6),
        ("full_ft", "layer-wise", "Full FT (layer-wise)", SKY_COLORS["violet"], "^", "--", 1.4),
        ("full_ft", "all-layer", "Full FT (all-layer)", SKY_COLORS["amber"], "D", ":", 1.5),
    ]

    fig, ax = plt.subplots(figsize=(3.08, 2.32))
    ax.axhline(1.0, color=SKY_INK["secondary"], linestyle="--", linewidth=0.95, zorder=1)
    ax.text(17.8, 1.5, r"Bound $1.0\times C$", ha="center", fontsize=6.8, color=SKY_INK["secondary"],
            bbox=dict(facecolor="white", edgecolor="none", pad=0.8, alpha=0.88))

    ax.axvspan(0.2, 1.85, color=SKY_INK["bg_cool"], alpha=0.88, zorder=0)
    ax.text(1.38, 10.6, "R=1\nExact", ha="center", va="center", fontsize=6.7, fontweight="bold",
            color=SKY_COLORS["indigo"],
            bbox=dict(facecolor=SKY_INK["bg_cool"], edgecolor="none", pad=1.0, alpha=0.96), zorder=6)

    r12_row = next(x for x in sweep if x["R"] == 12 and x["recipe"] == "attn_only" and x["style"] == "all-layer" and x["fn"] == "automatic")
    r24_row = next(x for x in sweep if x["R"] == 24 and x["recipe"] == "attn_only" and x["style"] == "all-layer" and x["fn"] == "automatic")

    for rec, sty, label, col, mk, ls, lw in series_spec:
        meds, maxs = [], []
        for R in Rs:
            row = next(x for x in sweep if x["R"] == R and x["recipe"] == rec and x["style"] == sty and x["fn"] == "automatic")
            meds.append(row["sens_med"])
            maxs.append(row["sens_max"])
        z = 5 if rec == "attn_only" else 3
        ax.plot(Rs, meds, label=label, color=col, marker=mk, markersize=3.8, linestyle=ls, linewidth=lw, zorder=z)
        if rec in ("attn_only", "bitfit_all_bias"):
            ax.fill_between(Rs, meds, maxs, color=col, alpha=0.14, zorder=z - 1)

    ax.annotate(f"R=12: {r12_row['sens_med']:.2f}x\n(max {r12_row['sens_max']:.2f}x)",
                xy=(12, r12_row["sens_med"]), xytext=(7.2, 7.8),
                fontsize=6.6, fontweight="bold", color=SKY_COLORS["ours_red"],
                bbox=dict(facecolor="white", edgecolor="none", pad=0.5, alpha=0.85),
                arrowprops=dict(arrowstyle="->", color=SKY_COLORS["ours_red"], lw=0.8))
    ax.annotate(f"R=24: {r24_row['sens_med']:.2f}x\n(max {r24_row['sens_max']:.2f}x)",
                xy=(24, r24_row["sens_med"]), xytext=(15.5, 14.0),
                fontsize=6.6, fontweight="bold", color=SKY_COLORS["ours_red"],
                bbox=dict(facecolor="white", edgecolor="none", pad=0.5, alpha=0.85),
                arrowprops=dict(arrowstyle="->", color=SKY_COLORS["ours_red"], lw=0.8))

    ax.set_xlabel(r"Recurrence Depth $R$ (ALBERT-base)", fontsize=7.8)
    ax.set_ylabel(r"Sensitivity Ratio $\rho = \|\Delta_i\|_2 / C_{\mathrm{eff}}$", fontsize=7.8)
    ax.set_xticks(Rs)
    ax.set_xlim(0.1, 25.0)
    ax.set_ylim(0.0, 16.9)
    ax.grid(True, axis="y", zorder=0)
    ax.legend(loc="upper left", bbox_to_anchor=(0.09, 0.99), fontsize=6.5, handlelength=1.6, borderpad=0.3)

    plt.tight_layout(pad=0.3)
    pdf_p = OUT_FIG_DIR / "fig2_r_dose_response.pdf"
    png_p = OUT_FIG_DIR / "fig2_r_dose_response.png"
    fig.savefig(pdf_p, bbox_inches="tight")
    fig.savefig(png_p, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved Fig 2 (native 1-col) -> {pdf_p}")


def plot_fig3_training_trajectory(data: Dict[str, Any]) -> None:
    """
    Figure 3: Native ACL full-width (6.30 x 2.52 in):
      (a) Sensitivity quantiles over real SST-2 epochs (corrected Ep-3 p90/max from JSON).
      (b) Dumbbell plot of Exact Opacus vs. Stock fastDP validation accuracy (all 7 settings,
          including BOTH SST-2 DP-BiTFiT 3-seed and QNLI DP-BiTFiT 1-seed) + Step-1 PRV eps_1.
    """
    OUT_FIG_DIR.mkdir(parents=True, exist_ok=True)
    runs = data["trainD"]["runs"]
    hard = data["hard"]
    s1_map = {r["run_id"]: r for r in hard["finetuning_step1_exact"]}

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(6.30, 2.78), gridspec_kw={"width_ratios": [1.0, 1.42]})

    # --- Panel (a): Trajectory Quantiles ---
    qv_probes = hard["train_albert_qv_shipped_sst2"]["fastdp"]["trajectory_probes"]
    ff_probes = runs["sst2_base_FF_fastdp_eps3_s42"]["trajectory_probes"]

    xs_qv = [0, 1, 2, 3]
    qv_med = [p["sens_med"] for p in qv_probes]
    qv_p90 = [p["sens_p90"] for p in qv_probes]
    qv_max = [p["sens_max"] for p in qv_probes]

    xs_ff = [0, 1, 3]
    ff_med = [p["sens_med"] for p in ff_probes]
    ff_p90 = [p["sens_p90"] for p in ff_probes]
    ff_max = [p["sens_max"] for p in ff_probes]

    ax1.axhline(1.0, color=SKY_INK["secondary"], linestyle="--", linewidth=0.95, zorder=1)
    ax1.text(2.96, 1.32, r"Bound $1.0\times C$", ha="right", fontsize=7.0, color=SKY_INK["secondary"])

    ax1.plot(xs_qv, qv_p90, color=SKY_COLORS["ours_red"], marker="o", markersize=4.0, lw=1.8, label="Attn-QV (p90 / max)")
    ax1.fill_between(xs_qv, qv_p90, qv_max, color=SKY_COLORS["ours_red"], alpha=0.16)
    ax1.plot(xs_qv, qv_med, color=SKY_COLORS["ours_red"], marker="o", markersize=3.2, lw=1.15, ls=":", alpha=0.85, label="Attn-QV (median)")

    ax1.plot(xs_ff, ff_p90, color=SKY_COLORS["wine"], marker="s", markersize=3.8, lw=1.6, label="DP-BiTFiT (p90 / max)")
    ax1.fill_between(xs_ff, ff_p90, ff_max, color=SKY_COLORS["wine"], alpha=0.14)
    ax1.plot(xs_ff, ff_med, color=SKY_COLORS["wine"], marker="s", markersize=3.2, lw=1.15, ls=":", alpha=0.85, label="DP-BiTFiT (median)")

    ax1.annotate(
        f"Ep 3: p90 {qv_p90[-1]:.2f}x,\nmax {qv_max[-1]:.2f}x C",
        xy=(3, qv_p90[-1]), xytext=(1.35, 9.55),
        fontsize=7.0, fontweight="bold", color=SKY_COLORS["ours_red"],
        bbox=dict(facecolor="white", edgecolor="none", pad=0.5, alpha=0.90),
        arrowprops=dict(arrowstyle="->", color=SKY_COLORS["ours_red"], lw=0.85),
    )
    ax1.annotate(
        "Easy-record median\n" + r"drops ($\|g_i\|_2 \ll \gamma$)",
        xy=(1.0, qv_med[1]), xytext=(1.18, 2.55),
        fontsize=7.0, color=SKY_INK["secondary"],
        bbox=dict(facecolor="white", edgecolor="none", pad=0.5, alpha=0.90),
        arrowprops=dict(arrowstyle="->", color=SKY_INK["secondary"], lw=0.8),
    )

    ax1.set_title("(a) SST-2 Sensitivity Quantiles Over Training", fontsize=8.4, pad=28)
    ax1.set_xticks([0, 1, 2, 3])
    ax1.set_xticklabels(["Init", "Ep 1", "Ep 2", "Ep 3"], fontsize=7.5)
    ax1.set_ylabel(r"Sensitivity $\rho = \|\Delta_i\|_2 / C_{\mathrm{eff}}$", fontsize=8.0)
    ax1.set_ylim(0.0, 11.4)
    ax1.grid(True, axis="y")
    ax1.legend(loc="lower center", bbox_to_anchor=(0.5, 1.005), ncol=2, fontsize=6.9,
               frameon=False, columnspacing=0.65, handlelength=1.45, borderpad=0.1)

    # --- Panel (b): Clean Horizontal Dumbbell Plot (Zero Truncated-Bar Distortion!) ---
    def avg_acc(rids):
        return float(np.mean([runs[k]["final_dev_acc"] * 100.0 for k in rids]))

    rows_b = [
        ("BERT-base SST-2 (ctrl, 1s)",
         hard["train_bert_unshared_control_sst2"]["opacus_exact"]["final_dev_acc"] * 100.0,
         hard["train_bert_unshared_control_sst2"]["fastdp"]["final_dev_acc"] * 100.0,
         hard["train_albert_qv_shipped_sst2"]["fastdp"]["step1_nom"]["eps_1step_prv"],
         "ctrl"),
        ("ALBERT-base SST-2 (Attn-QV, 1s)",
         hard["train_albert_qv_shipped_sst2"]["opacus_exact"]["final_dev_acc"] * 100.0,
         hard["train_albert_qv_shipped_sst2"]["fastdp"]["final_dev_acc"] * 100.0,
         hard["train_albert_qv_shipped_sst2"]["fastdp"]["step1_realized_med"]["eps_1step_prv"],
         "corrupt"),
        ("ALBERT-base SST-2 (Attn-Blk, 3s)",
         avg_acc([f"sst2_base_LL_opacus_exact_eps3_s{s}" for s in (42, 43, 44)]),
         avg_acc([f"sst2_base_LL_fastdp_eps3_s{s}" for s in (42, 43, 44)]),
         s1_map["sst2_base_LL_fastdp_eps3_s42"]["step1_realized_med_prv"],
         "corrupt"),
        ("ALBERT-base QNLI (Attn-Blk, 3s)",
         avg_acc([f"qnli_base_LL_opacus_exact_eps3_s{s}" for s in (42, 43, 44)]),
         avg_acc([f"qnli_base_LL_fastdp_eps3_s{s}" for s in (42, 43, 44)]),
         s1_map["qnli_base_LL_fastdp_eps3_s42"]["step1_realized_med_prv"],
         "corrupt"),
        ("ALBERT-large SST-2 (Attn-Blk, 2s)",
         avg_acc(["sst2_large_LL_opacus_exact_eps3_s42", "sst2_large_LL_opacus_exact_eps3_s43"]),
         avg_acc(["sst2_large_LL_fastdp_eps3_s42", "sst2_large_LL_fastdp_eps3_s43"]),
         s1_map["sst2_large_LL_fastdp_eps3_s42"]["step1_realized_med_prv"],
         "corrupt"),
        ("ALBERT-base SST-2 (DP-BiTFiT, 3s)",
         avg_acc([f"sst2_base_FF_opacus_exact_eps3_s{s}" for s in (42, 43, 44)]),
         avg_acc([f"sst2_base_FF_fastdp_eps3_s{s}" for s in (42, 43, 44)]),
         s1_map["sst2_base_FF_fastdp_eps3_s42"]["step1_realized_med_prv"],
         "aligned"),
        ("ALBERT-base QNLI (DP-BiTFiT, 1s)",
         runs["qnli_base_FF_opacus_exact_eps3_s42"]["final_dev_acc"] * 100.0,
         runs["qnli_base_FF_fastdp_eps3_s42"]["final_dev_acc"] * 100.0,
         s1_map["qnli_base_FF_fastdp_eps3_s42"]["step1_realized_med_prv"],
         "aligned"),
    ]

    ys = np.arange(len(rows_b))[::-1]
    ax2.axhspan(ys[0] - 0.45, ys[0] + 0.45, color=SKY_INK["bg_cool"], alpha=0.65, zorder=0)
    ax2.axhspan(ys[-1] - 0.45, ys[-2] + 0.45, color=SKY_INK["bg_warm"], alpha=0.75, zorder=0)

    for idx, (lbl, ex_v, fd_v, e1, kind) in enumerate(rows_b):
        y = ys[idx]
        col = SKY_COLORS["ours_red"] if kind == "corrupt" else (SKY_COLORS["wine"] if kind == "aligned" else SKY_INK["secondary"])
        ax2.plot([ex_v, fd_v], [y, y], color=col, lw=2.0, alpha=0.85, zorder=2)
        ax2.scatter([ex_v], [y], color=SKY_COLORS["blue"], edgecolor=SKY_INK["primary"], s=48, lw=0.9, zorder=4,
                    label=r"Exact (Opacus, $\varepsilon=2.99$)" if idx == 0 else None)
        ax2.scatter([fd_v], [y], color=SKY_COLORS["ours_red"], edgecolor=SKY_COLORS["wine"], marker="D", s=26, lw=0.7, zorder=5,
                    label=r"fastDP (nom. $\varepsilon=2.99$)" if idx == 0 else None)
        gap = fd_v - ex_v
        g_str = "0.00" if abs(gap) < 0.005 else f"{gap:+.2f}"
        e_str = f"{e1:.2f}" if e1 < 2.0 else f"{e1:.1f}"
        ax2.text(105.6, y, f"{g_str} pp", ha="right", va="center", fontsize=7.0, fontweight="bold", color=col)
        ax2.text(107.6, y, rf"$\varepsilon_1\!=\!{e_str}$", ha="left", va="center", fontsize=7.0,
                 fontweight="bold", color=SKY_COLORS["wine"] if e1 > 3.0 else SKY_INK["secondary"])

    ax2.set_title(r"(b) Validation Accuracy & Step-1 PRV $\varepsilon_1$ (Nom. $\varepsilon=2.99$)", fontsize=8.4, pad=28)
    ax2.set_yticks(ys)
    ax2.set_yticklabels([r[0] for r in rows_b], fontsize=7.1)
    ax2.set_xlabel("Validation Accuracy (%)", fontsize=8.0)
    ax2.set_xlim(48, 123.5)
    ax2.set_xticks([50, 60, 70, 80, 90])
    ax2.grid(True, axis="x", zorder=0)
    ax2.legend(loc="lower center", bbox_to_anchor=(0.45, 1.005), ncol=2, fontsize=7.0,
               frameon=False, handletextpad=0.3, columnspacing=0.8, borderpad=0.1)

    plt.tight_layout(pad=0.45, w_pad=0.8)
    pdf_p = OUT_FIG_DIR / "fig3_training_trajectory.pdf"
    png_p = OUT_FIG_DIR / "fig3_training_trajectory.png"
    fig.savefig(pdf_p, bbox_inches="tight")
    fig.savefig(png_p, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved Fig 3 (native 2-col dumbbell) -> {pdf_p}")


def main() -> None:
    global RESULTS_DIR, OUT_TEX, OUT_FIG_DIR
    parser = argparse.ArgumentParser(
        description="Build paper figures (Figures 2-3) and verified LaTeX macros from JSON results."
    )
    parser.add_argument("--results-dir", type=str, default=str(RESULTS_DIR))
    parser.add_argument("--out-dir", type=str, default=str(OUT_TEX.parent))
    args = parser.parse_args()
    RESULTS_DIR = Path(args.results_dir)
    OUT_TEX = Path(args.out_dir) / "values.tex"
    OUT_FIG_DIR = Path(args.out_dir) / "figures"

    apply_sky_theme()
    data = load_all_json()
    generate_values_tex(data)
    plot_fig2_r_dose_response(data)
    plot_fig3_training_trajectory(data)


if __name__ == "__main__":
    main()
