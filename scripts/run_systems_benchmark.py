#!/usr/bin/env python3
"""Single-GPU (24 GB) VRAM, Throughput, and Max-Batch Systems Benchmark.

Benchmarks our unified zero-materialization exact DP primitives (`ExactDPTiedGhost`, `ExactDPLoopedGhostLinear`,
and `ExactDPLoRALinear`) head-to-head against:
  - Non-private PyTorch baseline
  - Opacus 1.6.0 (ghost) -> explicit NotImplementedError on shared weights
  - Opacus 1.6.0 (hooks) -> exact, but materializes O(B V d) / O(B d_out d_in) per-example gradients!

Covers ALL 3 weight-sharing topologies on 1x RTX A5500 (24 GB VRAM, single GPU):
  1. Tied-embedding LLMs: GPT-2 (V=50k), SmolLM2-1.7B (V=49k), Qwen2.5-0.5B (V=152k!) across B in {1, 2, 4, 8, 16, 32}
  2. Cross-layer shared encoder: ALBERT-large-v2 (R=24, core q/v linear) across B in {4, 8, 16, 32}
  3. Looped LLMs: Ouro-1.4B (R=4, LoRA r=24) & Parcae-1.3B (R=8, LoRA r=24) across B in {4, 8, 16, 24}

Saves atomically (fsync) to `results/systems_benchmark_24gb.json`.
"""

from __future__ import annotations

import argparse
import gc
import json
import os
import sys
import time
import traceback
from pathlib import Path
from typing import Any, Callable, Dict, List

import torch
import torch.nn as nn
from opacus.grad_sample import GradSampleModule
from transformers import AutoModelForCausalLM, AutoModelForMaskedLM

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))
if str(ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(ROOT / "scripts"))

from dp_shared import (  # noqa: E402
    ExactDPLoopedGhostLinear,
    ExactDPTiedGhost,
    attach_standard_lora,
)
from dp_shared.exact_ghost import wrap_looped_lora  # noqa: E402
from dp_shared.looped_models import compute_lm_loss, load_looped_model  # noqa: E402
from run_ecosystem_audit import find_tied_embed_and_head  # noqa: E402

OUT_PATH = ROOT / "results/systems_benchmark_24gb.json"


def _atomic_save(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".json.tmp")
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)


def time_and_mem(step_fn: Callable[[], None], n_warmup: int = 2, n_iters: int = 5) -> Dict[str, Any]:
    gc.collect()
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    try:
        for _ in range(n_warmup):
            step_fn()
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        t0 = time.perf_counter()
        for _ in range(n_iters):
            step_fn()
        torch.cuda.synchronize()
        dt = (time.perf_counter() - t0) / n_iters
        peak_gb = torch.cuda.max_memory_allocated() / (1024 ** 3)
        return {"status": "OK", "sec_per_step": round(dt, 4), "peak_vram_gb": round(peak_gb, 3)}
    except torch.cuda.OutOfMemoryError as exc:
        traceback.clear_frames(exc.__traceback__)
        return {"status": "OOM", "sec_per_step": None, "peak_vram_gb": None}
    except Exception as exc:
        traceback.clear_frames(exc.__traceback__)
        return {"status": f"ERR:{type(exc).__name__}", "error": str(exc)[:160], "sec_per_step": None, "peak_vram_gb": None}


def bench_tied_embedding_models(device: str, rows: List[Dict[str, Any]]) -> None:
    specs = [
        ("gpt2", 50257, [4, 8, 16, 32, 64], 64, torch.float32),
        ("Qwen/Qwen2.5-0.5B", 151936, [1, 2, 4, 8, 16, 32, 64], 64, torch.bfloat16),
        ("HuggingFaceTB/SmolLM2-1.7B", 49152, [2, 4, 8, 16, 32], 64, torch.bfloat16),
    ]
    for mid, V, bs_list, T, dtype in specs:
        for method in ("non_private", "opacus_hooks", "exact_tied_ghost"):
            for B in bs_list:
                model = AutoModelForCausalLM.from_pretrained(mid, torch_dtype=dtype).to(device)
                for m in model.modules():
                    if isinstance(m, nn.Dropout):
                        m.p = 0.0
                model.train()
                pair = find_tied_embed_and_head(model)
                assert pair is not None
                emb, head = pair
                for p in model.parameters():
                    p.requires_grad_(False)
                emb.weight.requires_grad_(True)
                ids = torch.randint(10, min(V - 10, 20000), (B, T), device=device)

                if method == "non_private":
                    def step():
                        model.zero_grad(set_to_none=True)
                        loss = model(input_ids=ids, labels=ids).loss
                        loss.backward()
                    res = time_and_mem(step)
                elif method == "opacus_hooks":
                    gsm = GradSampleModule(model, batch_first=True, loss_reduction="mean", strict=False)
                    def step():
                        gsm.zero_grad(set_to_none=True)
                        if hasattr(emb.weight, "grad_sample"):
                            emb.weight.grad_sample = None
                        loss = gsm(input_ids=ids, labels=ids).loss
                        loss.backward()
                        gs = emb.weight.grad_sample
                        norms = gs.reshape(B, -1).float().pow(2).sum(dim=1).sqrt()
                        sc = torch.clamp(1.0 / (norms + 1e-12), max=1.0)
                        _ = (gs.float() * sc.view(B, 1, 1)).sum(dim=0)
                    res = time_and_mem(step)
                    gsm.remove_hooks()
                    del gsm
                else:
                    tg = ExactDPTiedGhost(emb, head, loss_scale=float(B))
                    def step():
                        model.zero_grad(set_to_none=True)
                        tg.start_capture()
                        loss = model(input_ids=ids, labels=ids).loss
                        loss.backward()
                        norms = torch.sqrt(tg.per_sample_sq_norm() + 1e-12)
                        sc = torch.clamp(1.0 / (norms + 1e-12), max=1.0)
                        _ = tg.accumulate_clipped_grad(sc)
                        tg.stop_and_clear()
                    res = time_and_mem(step)
                    tg.remove()
                    del tg

                sps = round(B / res["sec_per_step"], 2) if res["sec_per_step"] else None
                row = {"topology": "Topo1_TiedEmb", "model": mid, "vocab": V, "T": T, "B": B, "method": method, "samples_per_sec": sps, **res}
                rows.append(row)
                print(f"  [Topo1] {mid:26s} B={B:2d} {method:18s} | {res['status']:4s} vram={res['peak_vram_gb']} GB sps={sps}", flush=True)
                del step, model, emb, head, pair, ids; gc.collect(); torch.cuda.empty_cache()
                _atomic_save(OUT_PATH, {"rows": rows})
                if res["status"] == "OOM":
                    break


def bench_albert_shared(device: str, rows: List[Dict[str, Any]]) -> None:
    mid = "albert/albert-large-v2"
    # Test full core encoder (attn + 4096-wide FFN!) at T=32 (where (RT)^2 < d_ff*d_model -> ghost wins!) and T=64!
    for T, bs_list in [(32, [8, 16, 32, 64]), (64, [4, 8, 16, 32])]:
        for method in ("non_private", "opacus_hooks", "exact_looped_ghost"):
            for B in bs_list:
                model = AutoModelForMaskedLM.from_pretrained(mid, torch_dtype=torch.float32).to(device)
                for m in model.modules():
                    if isinstance(m, nn.Dropout):
                        m.p = 0.0
                model.train()
                for n, p in model.named_parameters():
                    p.requires_grad_("albert_layers" in n and ("query" in n or "key" in n or "value" in n or "dense" in n or "ffn" in n))
                target_lins = [m for n, m in model.named_modules() if isinstance(m, nn.Linear) and m.weight.requires_grad]
                active_p = [p for p in model.parameters() if p.requires_grad]
                ids = torch.randint(10, 20000, (B, T), device=device)

                if method == "non_private":
                    def step():
                        model.zero_grad(set_to_none=True)
                        model(input_ids=ids, labels=ids).loss.backward()
                    res = time_and_mem(step)
                elif method == "opacus_hooks":
                    gsm = GradSampleModule(model, batch_first=True, loss_reduction="mean", strict=False)
                    def step():
                        gsm.zero_grad(set_to_none=True)
                        for p in active_p:
                            if hasattr(p, "grad_sample"): p.grad_sample = None
                        gsm(input_ids=ids, labels=ids).loss.backward()
                        sq = torch.zeros(B, device=device)
                        for p in active_p:
                            sq += p.grad_sample.reshape(B, -1).pow(2).sum(dim=1)
                        sc = torch.clamp(1.0 / (sq.sqrt() + 1e-12), max=1.0)
                        for p in active_p:
                            _ = (p.grad_sample * sc.view([B] + [1] * (p.grad_sample.ndim - 1))).sum(dim=0)
                    res = time_and_mem(step)
                    gsm.remove_hooks()
                    del gsm
                else:
                    ghosts = [ExactDPLoopedGhostLinear(m, loss_scale=float(B)) for m in target_lins]
                    def step():
                        model.zero_grad(set_to_none=True)
                        for g in ghosts: g.start_capture()
                        model(input_ids=ids, labels=ids).loss.backward()
                        sq = torch.zeros(B, device=device)
                        for g in ghosts: sq += g.per_sample_sq_norm()
                        sc = torch.clamp(1.0 / (sq.sqrt() + 1e-12), max=1.0)
                        for g in ghosts: _ = g.accumulate_clipped_grad(sc)
                        for g in ghosts: g.stop_and_clear()
                    res = time_and_mem(step)
                    for g in ghosts: g.remove()
                    del ghosts

                sps = round(B / res["sec_per_step"], 2) if res["sec_per_step"] else None
                row = {"topology": "Topo2_ALBERT_R24", "model": mid, "R": 24, "T": T, "B": B, "method": method, "samples_per_sec": sps, **res}
                rows.append(row)
                print(f"  [Topo2] {mid:26s} T={T} B={B:2d} {method:18s} | {res['status']:4s} vram={res['peak_vram_gb']} GB sps={sps}", flush=True)
                del step, model, target_lins, active_p, ids; gc.collect(); torch.cuda.empty_cache()
                _atomic_save(OUT_PATH, {"rows": rows})
                if res["status"] == "OOM":
                    break


def bench_looped_llms(device: str, rows: List[Dict[str, Any]]) -> None:
    T = 128
    for alias, R in [("ouro-1.4b", 4), ("parcae-1.3b", 8)]:
        for method in ("non_private_lora", "opacus_hooks_lora", "exact_a4_lora"):
            for B in [4, 8, 12, 16, 24]:
                adapter = load_looped_model(alias, device=device, dtype=torch.bfloat16)
                model = adapter.model
                for m in model.modules():
                    if isinstance(m, nn.Dropout):
                        m.p = 0.0
                model.train()
                ids = torch.randint(10, 20000, (B, T), device=device)
                att = torch.ones((B, T), dtype=torch.long, device=device)
                lens = torch.full((B,), T, dtype=torch.long, device=device)

                if method == "non_private_lora":
                    _, active_p = attach_standard_lora(model, adapter.arch, "core_lora_biasFalse", r=24)
                    def step():
                        model.zero_grad(set_to_none=True)
                        compute_lm_loss(adapter, R, ids, att, lens).backward()
                    res = time_and_mem(step)
                elif method == "opacus_hooks_lora":
                    _, active_p = attach_standard_lora(model, adapter.arch, "core_lora_biasFalse", r=24)
                    gsm = GradSampleModule(model, batch_first=True, loss_reduction="mean", strict=False)
                    def step():
                        gsm.zero_grad(set_to_none=True)
                        for p in active_p:
                            if hasattr(p, "grad_sample"): p.grad_sample = None
                        compute_lm_loss(adapter, R, ids, att, lens).backward()
                        sq = torch.zeros(B, device=device)
                        for p in active_p:
                            sq += p.grad_sample.reshape(B, -1).float().pow(2).sum(dim=1)
                        sc = torch.clamp(1.0 / (sq.sqrt() + 1e-12), max=1.0)
                        for p in active_p:
                            _ = (p.grad_sample.float() * sc.view([B] + [1] * (p.grad_sample.ndim - 1))).sum(dim=0)
                    res = time_and_mem(step)
                    gsm.remove_hooks()
                    del gsm
                else:
                    wrapped = wrap_looped_lora(model, arch=adapter.arch, r_tied=24, R=R, mode="tied")
                    def step():
                        model.zero_grad(set_to_none=True)
                        for w in wrapped: w.reset_microbatch(capture=True, track_block_sq=False)
                        compute_lm_loss(adapter, R, ids, att, lens).backward()
                        sq = torch.zeros(B, device=device)
                        for w in wrapped:
                            for _, g in w.iter_param_and_per_sample_grad():
                                sq += g.float().reshape(B, -1).pow(2).sum(dim=1)
                        sc = torch.clamp(1.0 / (sq.sqrt() + 1e-12), max=1.0)
                        for w in wrapped:
                            for _, g in w.iter_param_and_per_sample_grad():
                                _ = (g.float() * sc.view([B] + [1] * (g.ndim - 1))).sum(dim=0)
                    res = time_and_mem(step)
                    del wrapped

                sps = round(B / res["sec_per_step"], 2) if res["sec_per_step"] else None
                row = {"topology": "Topo3_LoopedLLM", "model": f"{alias}_R{R}", "R": R, "T": T, "B": B, "method": method, "samples_per_sec": sps, **res}
                rows.append(row)
                print(f"  [Topo3] {alias:11s} R={R} B={B:2d} {method:18s} | {res['status']:4s} vram={res['peak_vram_gb']} GB sps={sps}", flush=True)
                del step, adapter, model, ids, att, lens; gc.collect(); torch.cuda.empty_cache()
                _atomic_save(OUT_PATH, {"rows": rows})
                if res["status"] == "OOM":
                    break


def main() -> None:
    global OUT_PATH
    parser = argparse.ArgumentParser(description="Single-GPU (24 GB) VRAM, throughput, and Max-B benchmark.")
    parser.add_argument("--device", type=str, default="cuda:0" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--out", type=str, default=str(OUT_PATH))
    args = parser.parse_args()
    OUT_PATH = Path(args.out)
    t0 = time.time()
    device = args.device
    gpu_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu"
    print(f"[24 GB Systems Benchmark] device={device} gpu={gpu_name}", flush=True)
    rows: List[Dict[str, Any]] = []
    bench_tied_embedding_models(device, rows)
    bench_albert_shared(device, rows)
    bench_looped_llms(device, rows)
    _atomic_save(OUT_PATH, {"runtime_s": round(time.time() - t0, 1), "rows": rows})
    print(f"=== 24 GB SYSTEMS BENCHMARK SAVED -> {OUT_PATH} ({time.time() - t0:.1f}s) ===", flush=True)


if __name__ == "__main__":
    main()
