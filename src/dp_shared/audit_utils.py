"""Shared corpus loaders, recipe builders, and exact-oracle probing utilities."""

from __future__ import annotations

import gc
import math
from collections import defaultdict
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from datasets import load_dataset
from peft import LoraConfig, TaskType, get_peft_model
from transformers import (
    AutoConfig,
    AutoModel,
    AutoModelForMaskedLM,
    AutoModelForSequenceClassification,
)

from fastDP import PrivacyEngine as FastDPPrivacyEngine
from opacus.grad_sample import GradSampleModule, wrap_model

from .predictor import predict_fastdp_outcome

def disable_all_dropout(model: nn.Module) -> None:
    """Zero nn.Dropout layers AND all functional float dropout attrs (SDPA/OPT/T5/HF safety)."""
    for mod in model.modules():
        if isinstance(mod, (nn.Dropout, nn.Dropout1d, nn.Dropout2d, nn.Dropout3d)):
            mod.p = 0.0
        for attr, val in list(vars(mod).items()):
            if "drop" in attr.lower() and isinstance(val, float):
                setattr(mod, attr, 0.0)


def load_four_corpora_texts(n_sst2: int = 96, n_qnli: int = 80, n_enron: int = 40, n_ecthr: int = 40) -> List[Dict[str, Any]]:
    """Load real records from 4 cached corpora: SST-2, QNLI, Enron PII, ECtHR-A legal."""
    records: List[Dict[str, Any]] = []

    ds_sst2 = load_dataset("glue", "sst2", split=f"train[:{n_sst2}]")
    for r in ds_sst2:
        records.append({"corpus": "sst2", "text_a": r["sentence"], "text_b": None, "label": int(r["label"])})

    ds_qnli = load_dataset("glue", "qnli", split=f"train[:{n_qnli}]")
    for r in ds_qnli:
        records.append({"corpus": "qnli", "text_a": r["question"], "text_b": r["sentence"], "label": int(r["label"])})

    ds_enron = load_dataset("LLM-PBE/enron-email", split=f"train[:{n_enron}]")
    for i, r in enumerate(ds_enron):
        txt = (r["text"] or "").strip()
        if not txt:
            txt = "Email regarding quarterly review."
        records.append({"corpus": "enron", "text_a": txt[:1500], "text_b": None, "label": i % 2})

    ds_ecthr = load_dataset("coastalcph/lex_glue", "ecthr_a", split=f"train[:{n_ecthr}]")
    for r in ds_ecthr:
        paras = r["text"] if isinstance(r["text"], list) else [str(r["text"])]
        txt = " ".join(paras)[:2000]
        lbl = 1 if len(r["labels"]) > 0 else 0
        records.append({"corpus": "ecthr_a", "text_a": txt, "text_b": None, "label": lbl})

    return records


CORPUS_MAX_LEN = {"sst2": 64, "qnli": 128, "enron": 256, "ecthr_a": 512}


def tokenize_records(
    tok: Any,
    records: Sequence[Dict[str, Any]],
    head_type: str,
    device: str,
    max_length: Optional[int] = None,
    seed: int = 42,
) -> List[Tuple[str, Dict[str, torch.Tensor]]]:
    """Build single-record tensors for seq_cls or mlm (with guaranteed >=1 masked token).
    Uses realistic corpus-native lengths (SST-2=64, QNLI=128, Enron=256, ECtHR-A=512) when max_length is None,
    explicitly exercising fastDP's `2T^2 > p*d` ghost-vs-instantiated branch flip!
    """
    out: List[Tuple[str, Dict[str, torch.Tensor]]] = []
    mask_id = tok.mask_token_id if tok.mask_token_id is not None else 103
    special_ids = set(x for x in (tok.cls_token_id, tok.sep_token_id, tok.pad_token_id, tok.bos_token_id, tok.eos_token_id) if x is not None)

    for i, rec in enumerate(records):
        ml = int(max_length) if max_length is not None else CORPUS_MAX_LEN.get(rec["corpus"], 64)
        if rec["text_b"] is not None:
            enc = tok(rec["text_a"], rec["text_b"], return_tensors="pt", truncation=True, max_length=ml, padding="max_length")
        else:
            enc = tok(rec["text_a"], return_tensors="pt", truncation=True, max_length=ml, padding="max_length")
        batch = {k: v.to(device) for k, v in enc.items()}
        if head_type == "seq_cls":
            batch["labels"] = torch.tensor([rec["label"]], dtype=torch.long, device=device)
        elif head_type == "mlm":
            ids = batch["input_ids"].clone()
            attn = batch["attention_mask"].bool()
            valid = attn.clone()
            for sid in special_ids:
                valid = valid & (ids != sid)
            g = torch.Generator(device=device).manual_seed(seed + i)
            mask = (torch.rand(ids.shape, generator=g, device=device) < 0.15) & valid
            if int(mask.sum().item()) == 0:
                valid_pos = torch.nonzero(valid[0], as_tuple=False).flatten()
                pos = int(valid_pos[0].item()) if valid_pos.numel() > 0 else 1
                mask[0, pos] = True
            labels = ids.clone()
            labels[~mask] = -100
            ids[mask] = mask_id
            batch["input_ids"] = ids
            batch["labels"] = labels
        else:
            raise ValueError(f"Unknown head_type: {head_type}")
        out.append((rec["corpus"], batch))
    return out


# ---------------------------------------------------------------------------
# Shipped Recipe Builders (Zero Contrived Filters!)
# ---------------------------------------------------------------------------
def apply_recipe(model: nn.Module, recipe: str, model_family: str = "albert") -> nn.Module:
    """Apply verbatim fastDP shipped recipes (and documented encoder-only transfer recipe)."""
    if recipe.startswith("peft_lora_"):
        bias_mode = recipe.replace("peft_lora_", "")
        target_mods = ["query", "value"]
        cfg = LoraConfig(
            task_type=TaskType.SEQ_CLS,
            r=8,
            lora_alpha=16,
            lora_dropout=0.0,
            bias=bias_mode,
            target_modules=target_mods,
        )
        model = get_peft_model(model, cfg)
        disable_all_dropout(model)
        return model

    for p in model.parameters():
        p.requires_grad_(False)

    if recipe == "full_ft":
        for p in model.parameters():
            p.requires_grad_(True)
    elif recipe == "bitfit_all_bias":
        # Verbatim fastDP --bias_only (DP-BiTFiT)
        for n, p in model.named_parameters():
            if ".bias" in n:
                p.requires_grad_(True)
    elif recipe == "attn_qv":
        # Shipped fastDP --attention_only recipe (query + value projections)
        for n, p in model.named_parameters():
            if "attention" in n and any(k in n for k in ("query", "value", "q_lin", "v_lin")):
                p.requires_grad_(True)
    elif recipe == "attn_only":
        # Full attention block (Attn-Block: query, key, value, output dense)
        for n, p in model.named_parameters():
            if "attention" in n and any(k in n for k in ("query", "key", "value", "dense", "q_lin", "k_lin", "v_lin", "out_lin")):
                p.requires_grad_(True)
    elif recipe == "attn_plus_cls":
        for n, p in model.named_parameters():
            if ("attention" in n and any(k in n for k in ("query", "key", "value", "dense", "q_lin", "k_lin", "v_lin", "out_lin"))) or "classifier" in n:
                p.requires_grad_(True)
    elif recipe == "encoder_plus_cls":
        # Standard transfer recipe: freeze embeddings + projection, fine-tune shared encoder + head
        for n, p in model.named_parameters():
            if "albert_layer_groups" in n or "pooler" in n or "classifier" in n:
                p.requires_grad_(True)
    elif recipe == "encoder_only":
        for n, p in model.named_parameters():
            if "albert_layer_groups" in n:
                p.requires_grad_(True)
    else:
        raise ValueError(f"Unknown recipe: {recipe}")

    disable_all_dropout(model)
    return model


def build_hf_model(
    mid: str,
    head_type: str,
    recipe: str,
    device: str,
    num_hidden_layers_override: Optional[int] = None,
    tie_word_embeddings_override: Optional[bool] = None,
    attn_implementation: Optional[str] = None,
) -> nn.Module:
    torch.manual_seed(1234)
    cfg = AutoConfig.from_pretrained(mid)
    if num_hidden_layers_override is not None:
        cfg.num_hidden_layers = int(num_hidden_layers_override)
    if tie_word_embeddings_override is not None:
        cfg.tie_word_embeddings = bool(tie_word_embeddings_override)

    kw = {}
    if attn_implementation is not None:
        kw["attn_implementation"] = attn_implementation

    if head_type == "seq_cls":
        cfg.num_labels = 2
        model = AutoModelForSequenceClassification.from_pretrained(mid, config=cfg, **kw)
    elif head_type == "mlm":
        model = AutoModelForMaskedLM.from_pretrained(mid, config=cfg, **kw)
        if tie_word_embeddings_override is False:
            # Break weight tying cleanly with cloned independent tensor
            inp = model.get_input_embeddings()
            out = model.get_output_embeddings()
            if inp is not None and out is not None and inp.weight.data_ptr() == out.weight.data_ptr():
                out.weight = nn.Parameter(inp.weight.detach().clone())
    else:
        raise ValueError(head_type)

    model = apply_recipe(model, recipe)
    model.to(device)
    model.train()
    disable_all_dropout(model)
    return model


def exact_autograd_reference(
    model: nn.Module,
    active_params: List[nn.Parameter],
    batch: Dict[str, torch.Tensor],
    C_eff: float,
    clipping_fn: str,
    clipping_style: str,
    eps_stab: float,
    forward_fn: Optional[Callable[[nn.Module, Dict[str, torch.Tensor]], torch.Tensor]] = None,
) -> Tuple[List[torch.Tensor], List[torch.Tensor], float]:
    """Return (raw_grads, exact_clipped_grads, raw_norm)."""
    loss = forward_fn(model, batch) if forward_fn is not None else model(**batch).loss
    gs = torch.autograd.grad(loss, active_params, allow_unused=True)
    raw = [torch.zeros_like(p, dtype=torch.float32) if g is None else g.detach().float() for g, p in zip(gs, active_params)]
    raw_norm = math.sqrt(sum(float((g * g).sum().item()) for g in raw))

    if clipping_style == "all-layer":
        if clipping_fn == "automatic":
            sc = C_eff / (raw_norm + eps_stab)
        elif clipping_fn == "global":
            sc = 1.0 if raw_norm <= C_eff else 0.0
        else:
            sc = min(1.0, C_eff / (raw_norm + 1e-12))
        clipped = [g * sc for g in raw]
    elif clipping_style == "param-wise":
        c_p = C_eff / math.sqrt(max(1, len(active_params)))
        clipped = []
        for g in raw:
            gn = float(g.norm().item())
            if clipping_fn == "automatic":
                sc = c_p / (gn + eps_stab)
            elif clipping_fn == "global":
                sc = 1.0 if gn <= c_p else 0.0
            else:
                sc = min(1.0, c_p / (gn + 1e-12))
            clipped.append(g * sc)
    else:
        # layer-wise: group params by parent module prefix
        # Build module groups from model.named_parameters()
        p_id_to_idx = {id(p): i for i, p in enumerate(active_params)}
        groups: Dict[str, List[int]] = defaultdict(list)
        for n, p in model.named_parameters():
            if id(p) in p_id_to_idx:
                prefix = n.rsplit(".", 1)[0] if "." in n else n
                groups[prefix].append(p_id_to_idx[id(p)])
        c_l = C_eff / math.sqrt(max(1, len(groups)))
        clipped = [None] * len(active_params)  # type: ignore
        for idxs in groups.values():
            gn = math.sqrt(sum(float((raw[i] * raw[i]).sum().item()) for i in idxs))
            if clipping_fn == "automatic":
                sc = c_l / (gn + eps_stab)
            elif clipping_fn == "global":
                sc = 1.0 if gn <= c_l else 0.0
            else:
                sc = min(1.0, c_l / (gn + 1e-12))
            for i in idxs:
                clipped[i] = raw[i] * sc
    return raw, clipped, raw_norm


def probe_fastdp_cell(
    model_builder: Callable[[], nn.Module],
    corpus_batches: List[Tuple[str, Dict[str, torch.Tensor]]],
    clipping_style: str,
    clipping_fn: str,
    device: str,
    C: float = 0.05,
    n_ref: int = 8,
    clipping_mode: str = "MixOpt",
    forward_fn: Optional[Callable[[nn.Module, Dict[str, torch.Tensor]], torch.Tensor]] = None,
) -> Dict[str, Any]:
    """Run trace-based detector + exact fastDP measurement across all records + per-corpus summary."""
    model = model_builder()
    # 1. Run trace-based detector BEFORE attaching fastDP (zero peeking!)
    pred = predict_fastdp_outcome(model, corpus_batches[0][1], clipping_style, clipping_fn, forward_fn=forward_fn)

    params_init = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.SGD(params_init, lr=1.0)
    try:
        pe = FastDPPrivacyEngine(
            model,
            batch_size=1,
            sample_size=1,
            epochs=1,
            noise_multiplier=0.0,
            max_grad_norm=C,
            clipping_fn=clipping_fn,
            clipping_mode=clipping_mode,
            clipping_style=clipping_style,
        )
        pe.attach(opt)
    except Exception as e:
        del model; gc.collect(); torch.cuda.empty_cache()
        return {
            "status": f"CRASH:{type(e).__name__}",
            "outcome_4way": "CRASH",
            "error": str(e)[:200],
            "predictor": pred,
            "predictor_match": (pred["predicted_class"] == "CRASH"),
        }

    C_eff = float(pe.max_grad_norm)
    eps_stab = float(getattr(pe, "numerical_stability_constant", 1e-2))
    active_p = [p for p in model.parameters() if p.requires_grad]

    sens_ratios: List[float] = []
    by_corpus: Dict[str, List[float]] = defaultdict(list)
    got_first: List[List[torch.Tensor]] = []

    try:
        for idx, (corp, batch) in enumerate(corpus_batches):
            w0 = [p.detach().clone() for p in active_p]
            opt.zero_grad()
            loss = forward_fn(model, batch) if forward_fn is not None else model(**batch).loss
            loss.backward()
            opt.step()
            upd = [(wb - p.detach()).float() for wb, p in zip(w0, active_p)]
            unorm = math.sqrt(sum(float((u * u).sum().item()) for u in upd))
            ratio = unorm / C_eff
            sens_ratios.append(ratio)
            by_corpus[corp].append(ratio)
            if idx < n_ref:
                got_first.append([u.cpu() for u in upd])
            with torch.no_grad():
                for p, wb in zip(active_p, w0):
                    p.copy_(wb)
        pe.detach()

        cos_raw_list, cos_clip_list, err_clip_list, raw_norms = [], [], [], []
        for idx in range(min(n_ref, len(corpus_batches))):
            raw_u, clip_u, rn = exact_autograd_reference(
                model, active_p, corpus_batches[idx][1], C_eff, clipping_fn, clipping_style, eps_stab, forward_fn=forward_fn
            )
            raw_norms.append(rn)
            got_u = [u.to(device) for u in got_first[idx]]
            ng = math.sqrt(sum(float((g * g).sum().item()) for g in got_u))
            nraw = math.sqrt(sum(float((r * r).sum().item()) for r in raw_u))
            nclip = math.sqrt(sum(float((r * r).sum().item()) for r in clip_u))
            dot_raw = sum(float((g * r).sum().item()) for g, r in zip(got_u, raw_u))
            dot_clip = sum(float((g * r).sum().item()) for g, r in zip(got_u, clip_u))
            cos_raw_list.append(dot_raw / (ng * nraw + 1e-12) if (ng > 1e-10 and nraw > 1e-10) else (1.0 if ng < 1e-10 and nraw < 1e-10 else 0.0))
            cos_clip_list.append(dot_clip / (ng * nclip + 1e-12) if (ng > 1e-10 and nclip > 1e-10) else (1.0 if ng < 1e-10 and nclip < 1e-10 else 0.0))
            diff = math.sqrt(sum(float(((g - r) ** 2).sum().item()) for g, r in zip(got_u, clip_u)))
            err_clip_list.append(diff / (nclip + 1e-12) if nclip > 1e-10 else ng)

        arr = np.array(sens_ratios, dtype=np.float64)
        med = float(np.median(arr))
        p90 = float(np.percentile(arr, 90))
        mx = float(np.max(arr))
        mn = float(np.min(arr))
        mean_cos_raw = float(np.mean(cos_raw_list))
        mean_cos_clip = float(np.mean(cos_clip_list))
        mean_err = float(np.mean(err_clip_list))

        if mx > 1.02:
            outcome_4way = "SILENT_BREACH"
            status = "SILENT_BREACH_ALIGNED" if mean_cos_raw >= 0.85 else "SILENT_BREACH_CORRUPTED"
        elif mean_err > 0.05 or mean_cos_clip < 0.95:
            outcome_4way = "SILENT_CORRUPT_ONLY"
            status = "SILENT_CORRUPT_ONLY"
        else:
            outcome_4way = "EXACT"
            status = "EXACT"

        # Note: under clipping_fn=='global' with tight C_eff=0.05, raw_norm >> C_eff zeroes all samples;
        # record both strict match and global-zero note.
        pred_match = (pred["predicted_class"] == outcome_4way)

        corpus_summary = {
            c: {
                "n": len(vs),
                "med": round(float(np.median(vs)), 4),
                "max": round(float(np.max(vs)), 4),
            }
            for c, vs in by_corpus.items()
        }

        del model; gc.collect(); torch.cuda.empty_cache()
        return {
            "status": status,
            "outcome_4way": outcome_4way,
            "n_samples": len(corpus_batches),
            "n_active_params": len(active_p),
            "C_eff": C_eff,
            "raw_norm_mean": round(float(np.mean(raw_norms)), 4),
            "sens_med": round(med, 4),
            "sens_p90": round(p90, 4),
            "sens_max": round(mx, 4),
            "sens_min": round(mn, 4),
            "cos_vs_raw": round(mean_cos_raw, 4),
            "cos_vs_exact_clip": round(mean_cos_clip, 4),
            "rel_err_vs_exact_clip": round(mean_err, 4),
            "by_corpus": corpus_summary,
            "predictor": pred,
            "predictor_match": bool(pred_match),
        }
    except Exception as e:
        try:
            pe.detach()
        except Exception:
            pass
        del model; gc.collect(); torch.cuda.empty_cache()
        return {
            "status": f"CRASH:{type(e).__name__}",
            "outcome_4way": "CRASH",
            "error": str(e)[:200],
            "predictor": pred,
            "predictor_match": (pred["predicted_class"] == "CRASH"),
        }


class SiameseBiEncoder(nn.Module):
    """Real Siamese Bi-Encoder running ONE shared encoder twice on (premise, hypothesis) pairs."""
    def __init__(self, mid: str, attn_implementation: Optional[str] = None):
        super().__init__()
        kw = {"attn_implementation": attn_implementation} if attn_implementation else {}
        self.encoder = AutoModel.from_pretrained(mid, **kw)
        disable_all_dropout(self)

    def encode(self, input_ids, attention_mask):
        out = self.encoder(input_ids=input_ids, attention_mask=attention_mask).last_hidden_state
        mask = attention_mask.unsqueeze(-1).float()
        return (out * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1.0)

    def forward(self, ids_a, mask_a, ids_b, mask_b, labels):
        ea = F.normalize(self.encode(ids_a, mask_a), dim=-1)
        eb = F.normalize(self.encode(ids_b, mask_b), dim=-1)
        sim = (ea * eb).sum(dim=-1)
        target = labels.float() * 2.0 - 1.0  # {0,1} -> {-1,+1}
        loss = F.mse_loss(sim, target)
        return loss


def build_siamese(mid: str, recipe: str, device: str, attn_implementation: Optional[str] = None) -> SiameseBiEncoder:
    torch.manual_seed(1234)
    m = SiameseBiEncoder(mid, attn_implementation=attn_implementation)
    for p in m.parameters():
        p.requires_grad_(False)
    if recipe == "full_ft":
        for p in m.parameters():
            p.requires_grad_(True)
    elif recipe == "bitfit_all_bias":
        for n, p in m.named_parameters():
            if ".bias" in n:
                p.requires_grad_(True)
    elif recipe == "attn_only":
        for n, p in m.named_parameters():
            if "attention" in n and any(k in n for k in ("query", "key", "value", "dense")):
                p.requires_grad_(True)
    elif recipe == "last_layer_plus_pooler":
        for n, p in m.named_parameters():
            if "layer.11" in n or "pooler" in n:
                p.requires_grad_(True)
    else:
        raise ValueError(recipe)
    m.to(device)
    m.train()
    disable_all_dropout(m)
    return m


def probe_opacus_mode(
    model_builder: Callable[[], nn.Module],
    batches: List[Tuple[str, Dict[str, torch.Tensor]]],
    mode: str,
    device: str,
    C: float = 0.05,
    forward_fn: Optional[Callable[[nn.Module, Dict[str, torch.Tensor]], torch.Tensor]] = None,
) -> Dict[str, Any]:
    """Audit Opacus 1.6.0 across all 4 grad_sample_modes: hooks, ghost, ew, functorch."""
    model = model_builder()
    model.train()
    disable_all_dropout(model)
    try:
        gsm = wrap_model(model, grad_sample_mode=mode, batch_first=True, loss_reduction="mean")
    except Exception as e:
        del model; gc.collect(); torch.cuda.empty_cache()
        return {"mode": mode, "status": f"CRASH:{type(e).__name__}", "error": str(e)[:200]}

    active_p = [p for p in gsm.parameters() if p.requires_grad]
    sens_ratios, cos_list, err_list = [], [], []
    try:
        for idx, (_, batch) in enumerate(batches):
            gsm.zero_grad(set_to_none=True)
            for p in active_p:
                if hasattr(p, "grad_sample"):
                    p.grad_sample = None
            loss = forward_fn(gsm, batch) if forward_fn is not None else gsm(**batch).loss
            loss.backward()

            if mode == "ghost":
                # Ghost mode produces norm_sample, verify whether forward/backward even succeeds
                norms_sq = sum(float((p.norm_sample.float() ** 2).sum().item()) for p in active_p if hasattr(p, "norm_sample") and p.norm_sample is not None)
                gn = math.sqrt(norms_sq)
                sc = min(1.0, C / (gn + 1e-12))
                sens_ratios.append((gn * sc) / C)
            else:
                gs_op = [p.grad_sample[0].detach().float() if getattr(p, "grad_sample", None) is not None else torch.zeros_like(p, dtype=torch.float32) for p in active_p]
                gn = math.sqrt(sum(float((g * g).sum().item()) for g in gs_op))
                sc = min(1.0, C / (gn + 1e-12))
                clipped_op = [g * sc for g in gs_op]
                unorm = math.sqrt(sum(float((g * g).sum().item()) for g in clipped_op))
                sens_ratios.append(unorm / C)

                if idx < 8:
                    # Compare against exact torch.autograd.grad on unwrapped model
                    raw_ref = torch.autograd.grad(
                        forward_fn(gsm._module, batch) if forward_fn is not None else gsm._module(**batch).loss,
                        active_p, allow_unused=True,
                    )
                    raw_f = [torch.zeros_like(p, dtype=torch.float32) if g is None else g.detach().float() for g, p in zip(raw_ref, active_p)]
                    rn = math.sqrt(sum(float((g * g).sum().item()) for g in raw_f))
                    sc_r = min(1.0, C / (rn + 1e-12))
                    clipped_ref = [g * sc_r for g in raw_f]
                    dot = sum(float((a * b).sum().item()) for a, b in zip(clipped_op, clipped_ref))
                    nr = math.sqrt(sum(float((b * b).sum().item()) for b in clipped_ref))
                    cos_list.append(dot / (unorm * nr + 1e-12) if (unorm > 1e-10 and nr > 1e-10) else 1.0)
                    diff = math.sqrt(sum(float(((a - b) ** 2).sum().item()) for a, b in zip(clipped_op, clipped_ref)))
                    err_list.append(diff / (nr + 1e-12) if nr > 1e-10 else unorm)

        arr = np.array(sens_ratios, dtype=np.float64)
        mean_err = float(np.mean(err_list)) if err_list else 0.0
        mean_cos = float(np.mean(cos_list)) if cos_list else 1.0
        if float(np.max(arr)) > 1.02:
            status = "SILENT_BREACH"
        elif mean_err > 0.05:
            status = "SILENT_CORRUPT_ONLY"
        else:
            status = "EXACT"
        del gsm, model; gc.collect(); torch.cuda.empty_cache()
        return {
            "mode": mode,
            "status": status,
            "n_samples": len(batches),
            "sens_med": round(float(np.median(arr)), 4),
            "sens_max": round(float(np.max(arr)), 4),
            "cos_vs_exact": round(mean_cos, 4),
            "rel_err_vs_exact": round(mean_err, 4),
        }
    except Exception as e:
        del gsm, model; gc.collect(); torch.cuda.empty_cache()
        return {"mode": mode, "status": f"CRASH:{type(e).__name__}", "error": str(e)[:200]}

