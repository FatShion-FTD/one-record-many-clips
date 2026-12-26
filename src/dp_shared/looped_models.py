"""Self-contained loaders and causal-LM loss helpers for recurrent-depth looped LLMs.

Supports:
  - Ouro-1.4B (`ByteDance/Ouro-1.4B`, HuggingFace `trust_remote_code=True`)
  - Parcae-1.3B (`SandyResearch/parcae-1.3b`, requires optional `parcae_lm` package)
"""

from __future__ import annotations

import json
import os
import sys
import warnings
from contextlib import contextmanager
from dataclasses import dataclass
from typing import Any, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from datasets import load_dataset


@dataclass(frozen=True)
class LoopedModelSpec:
    alias: str
    repo_id: str
    revision: str
    arch: str  # "ouro" | "parcae"
    default_steps: int
    tokenizer_repo: Optional[str] = None
    tokenizer_revision: Optional[str] = None


PINNED_LOOPED_MODELS = {
    "ouro-1.4b": LoopedModelSpec(
        alias="ouro-1.4b",
        repo_id="ByteDance/Ouro-1.4B",
        revision="574fa66cb8bf",
        arch="ouro",
        default_steps=4,
    ),
    "parcae-1.3b": LoopedModelSpec(
        alias="parcae-1.3b",
        repo_id="SandyResearch/parcae-1.3b",
        revision="517f8e6add92",
        arch="parcae",
        default_steps=8,
        tokenizer_repo="SandyResearch/parcae-tokenizer",
        tokenizer_revision="6247b5d0592876b73660f34c2dd16c9db9e9045c",
    ),
}


@contextmanager
def _local_seed(seed: int, device: torch.device):
    devices = [device.index] if device.type == "cuda" else []
    with torch.random.fork_rng(devices=devices, enabled=True):
        torch.manual_seed(seed)
        if device.type == "cuda":
            torch.cuda.manual_seed(seed)
        yield


@contextmanager
def parcae_per_record_init(
    model: nn.Module,
    row_seeds: List[int],
    lengths: torch.Tensor,
    device: torch.device,
):
    """Ensure each record's stochastic state initialization depends only on its own seed and length."""
    native = type(model).initialize_state
    lens = [int(n) for n in lengths.tolist()]

    def _init(input_embeds: torch.Tensor) -> torch.Tensor:
        bsz, seqlen = input_embeds.shape[:2]
        assert bsz == len(row_seeds)
        out = None
        for b in range(bsz):
            n = min(seqlen, lens[b])
            with _local_seed(row_seeds[b], device):
                xb = native(model, input_embeds[b : b + 1, :n])
            if out is None:
                out = xb.new_zeros((bsz, seqlen, xb.shape[-1]))
            out[b, :n] = xb[0]
        return out

    model.initialize_state = _init
    try:
        yield
    finally:
        if "initialize_state" in model.__dict__:
            del model.__dict__["initialize_state"]


class LoopedModelHandle:
    """Minimal wrapper pairing a looped model, tokenizer, and step-override context."""

    def __init__(self, model: nn.Module, tokenizer: Any, alias: str, arch: str):
        self.model = model
        self.tokenizer = tokenizer
        self.alias = alias
        self.arch = arch

    @contextmanager
    def loop_override(self, num_steps: int, exit_at_step: Optional[int] = None):
        if self.arch != "ouro":
            yield
            return
        m = self.model
        saved = (m.model.total_ut_steps, m.config.total_ut_steps, getattr(m, "early_exit_step", None))
        try:
            m.model.total_ut_steps = m.config.total_ut_steps = int(num_steps)
            if exit_at_step is not None:
                m.early_exit_step = exit_at_step
            yield
        finally:
            m.model.total_ut_steps, m.config.total_ut_steps, m.early_exit_step = saved


def _patch_ouro_cache(model: nn.Module) -> None:
    module = sys.modules.get(type(model).__module__)
    cls = getattr(module, "UniversalTransformerCache", None) if module is not None else None
    if cls is None:
        return
    if "get_mask_sizes" not in vars(cls):
        def get_mask_sizes(self, cache_position: torch.Tensor, layer_idx: int = 0):
            return self.get_seq_length(layer_idx) + cache_position.shape[0], 0
        cls.get_mask_sizes = get_mask_sizes


def load_looped_model(
    alias: str,
    device: str = "cuda:0",
    dtype: torch.dtype = torch.bfloat16,
    load_tokenizer: bool = True,
) -> LoopedModelHandle:
    """Load Ouro-1.4B or Parcae-1.3B cleanly without external project dependencies."""
    if alias not in PINNED_LOOPED_MODELS:
        raise ValueError(f"Unsupported looped model alias: {alias!r}. Expected one of {list(PINNED_LOOPED_MODELS)}")
    spec = PINNED_LOOPED_MODELS[alias]
    cache_dir = os.environ.get("HF_HUB_CACHE")

    if spec.arch == "ouro":
        from transformers import AutoModelForCausalLM, AutoTokenizer

        model = AutoModelForCausalLM.from_pretrained(
            spec.repo_id,
            revision=spec.revision,
            torch_dtype=dtype,
            trust_remote_code=True,
            cache_dir=cache_dir,
        ).to(device).eval()
        _patch_ouro_cache(model)
        tok = (
            AutoTokenizer.from_pretrained(
                spec.repo_id,
                revision=spec.revision,
                trust_remote_code=True,
                cache_dir=cache_dir,
            )
            if load_tokenizer
            else None
        )
        return LoopedModelHandle(model=model, tokenizer=tok, alias=alias, arch="ouro")

    # Parcae-1.3B (requires upstream `parcae_lm`)
    from huggingface_hub import hf_hub_download
    from parcae_lm.attention_backends import flash_attention as fa
    from parcae_lm.models.parcae.config import ParcaeConfig
    from parcae_lm.models.parcae.parcae import Parcae
    from transformers import PreTrainedTokenizerFast

    fa._override_impl = "sdpa"
    cfg_path = hf_hub_download(spec.repo_id, "config.json", revision=spec.revision, cache_dir=cache_dir)
    w_path = hf_hub_download(spec.repo_id, "pytorch_model.bin", revision=spec.revision, cache_dir=cache_dir)
    with open(cfg_path) as f:
        cfg = json.load(f)
    cfg.pop("_class_name", None)
    cfg["use_fused_head"] = "pytorch"
    cfg["skip_initialization"] = True

    model = Parcae(ParcaeConfig(**cfg))
    sd = torch.load(w_path, map_location="cpu", weights_only=True)
    cleaned = {}
    for k, v in sd.items():
        for pref in ("module.", "_orig_mod.", "model."):
            while k.startswith(pref):
                k = k[len(pref):]
        cleaned[k] = v
    missing, unexpected = model.load_state_dict(cleaned, strict=False)
    if unexpected:
        warnings.warn(f"Ignored {len(unexpected)} unexpected keys loading {spec.repo_id}")
    own = model.state_dict(keep_vars=True)
    loaded_ptrs = {own[k].data_ptr() for k in cleaned if k in own}
    missing = [k for k in missing if k != "freqs_cis" and own[k].data_ptr() not in loaded_ptrs]
    if missing:
        raise RuntimeError(f"Missing keys for {spec.repo_id}: {missing[:5]}")

    model = model.to(dtype=dtype)
    model.freqs_cis = model._precompute_freqs_cis()
    model = model.to(device).eval()

    tok = None
    if load_tokenizer:
        tok_path = hf_hub_download(
            spec.tokenizer_repo or spec.repo_id,
            "tokenizer.json",
            revision=spec.tokenizer_revision or spec.revision,
            cache_dir=cache_dir,
        )
        tok = PreTrainedTokenizerFast(
            tokenizer_file=tok_path,
            bos_token="<|bos|>",
            eos_token="<|eos|>",
            pad_token="<|pad|>",
            padding_side="right",
            clean_up_tokenization_spaces=False,
        )
        tok.model_max_length = int(model.config.block_size)

    return LoopedModelHandle(model=model, tokenizer=tok, alias=alias, arch="parcae")


def compute_lm_loss(
    handle: LoopedModelHandle,
    R: int,
    ids: torch.Tensor,
    att: torch.Tensor,
    lengths: torch.Tensor,
    step_seed: int = 12345,
) -> torch.Tensor:
    """Compute mean per-record causal-LM cross-entropy loss at recurrent depth R."""
    model = handle.model
    bsz = ids.shape[0]
    dev = ids.device

    if handle.arch == "ouro":
        with handle.loop_override(num_steps=R, exit_at_step=R - 1):
            logits = model(input_ids=ids, attention_mask=att, use_cache=False).logits
        shift_l = logits[:, :-1, :].contiguous()
    elif handle.arch == "parcae":
        pair = torch.tensor([0, R], dtype=torch.long)
        row_seeds = [((step_seed * 1000003) ^ (rid * 2654435761)) & 0x7FFFFFFF for rid in range(bsz)]
        with parcae_per_record_init(model, row_seeds, (lengths - 1).clamp(min=1), dev):
            shift_l = model(ids[:, :-1], num_steps_pair=pair, return_logits=True)["logits"]
    else:
        logits = model(input_ids=ids, attention_mask=att, use_cache=False).logits
        shift_l = logits[:, :-1, :].contiguous()

    shift_y = ids[:, 1:].contiguous().clone()
    shift_m = att[:, 1:].contiguous()
    shift_y[shift_m == 0] = -100
    seq_m, vocab = shift_l.shape[1], shift_l.shape[2]
    tok_ce = F.cross_entropy(
        shift_l.reshape(-1, vocab).float(),
        shift_y.reshape(-1),
        ignore_index=-100,
        reduction="none",
    ).view(bsz, seq_m)
    mask = (shift_y != -100).float()
    per_loss = (tok_ce * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1.0)
    return per_loss.mean()


def load_enron_lm_samples(
    handle: LoopedModelHandle,
    n: int,
    device: str,
    max_length: int = 128,
) -> List[Tuple[torch.Tensor, torch.Tensor, torch.Tensor]]:
    """Load n real Enron email sequences tokenized for causal-LM auditing."""
    tok = handle.tokenizer
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    ds = load_dataset("LLM-PBE/enron-email", split=f"train[:{max(64, n * 2)}]")
    out: List[Tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = []
    for row in ds:
        txt = (row["text"] or "").strip()
        if len(txt) < 40:
            continue
        enc = tok(txt[:1500], return_tensors="pt", truncation=True, max_length=max_length, padding="max_length")
        ids = enc["input_ids"].to(device)
        att = enc["attention_mask"].to(device)
        if int(att.sum().item()) < 8:
            continue
        lengths = att.sum(dim=1).long()
        out.append((ids, att, lengths))
        if len(out) >= n:
            break
    return out
