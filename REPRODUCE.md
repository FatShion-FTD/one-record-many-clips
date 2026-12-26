# Reproduction Guide

All experiments run on a single 24 GB GPU (FP32 for encoder/classification audits and fine-tuning; BF16 for looped LLMs and `Qwen2.5`/`SmolLM2-1.7B` 24 GB systems benchmarks) with results written to `./results/` by default. Set `HF_HOME` to control HuggingFace cache placement.

## Quick Artifact Verification from Recorded Results (CPU Only)

Precomputed numeric summary JSONs for all experiments are included under `results/` (containing only aggregate statistics, zero raw dataset text). Regenerate all 447 paper LaTeX macros and Figures 1(c), 2, and 3 in under 5 seconds on CPU:

```bash
python scripts/build_paper_artifacts.py --results-dir results --out-dir artifacts
python scripts/plot_fig1_panel_c.py --results-dir results --out artifacts/figures/fig1_panel_c.png
```

## Full GPU Execution Order

To recompute all JSONs from scratch on a GPU, run `run_finetuning.py` **before** `run_shipped_hardening.py` (which reads `results/finetuning_results.json` to compute exact Step-1 PRV privacy loss across completed runs), and run all experiment scripts before `build_paper_artifacts.py` and `plot_fig1_panel_c.py`.

## Paper Table and Figure Map

| Paper Element | Description | Script / Command |
|---|---|---|
| Minimal Reproducers (§1, §3, §4, §6) | Synthetic CPU check + ALBERT `--attention_only` / `DP-BiTFiT`, SmolLM2/GPT-2 tied, Opacus T5, Exact Ghost, Guard | `python scripts/minimal_reproducers.py --synthetic-only` (CPU) or `python scripts/minimal_reproducers.py --device cuda:0 --case all` |
| **Figure 2**, **Table 1** (top/middle), **Tables 4–6** | 4-corpus ALBERT matrix (`base`/`large`/`xlarge`/`xxlarge`), $R \in \{1..24\}$ dose-response, tied/untied MLM, Siamese bi-encoders, carry-over, remove-one ($B \in \{1,4,16\}$), trace-based detector (260 cells), `Opacus`/`fastDP-Ext`/`torch.func` contrast, Fail-Closed Guard 10-case regression | `python scripts/run_diagnostic_matrix.py --device cuda:0 --out results/diagnostic_matrix.json` |
| **Table 1** (bottom: Tied Decoder & Looped LLMs), **Table 4** (extra tied), **Table 6** | Tied decoder LLMs (`GPT-2`, `SmolLM2-135M/1.7B`, `Qwen2.5-0.5B`, `OPT-125M`, `T5-small`) and looped LLMs (`Ouro-1.4B`, `Parcae-1.3B`) | `python scripts/run_ecosystem_audit.py --device cuda:0 --out results/ecosystem_sharing_audit.json` |
| **Table 2** | Per-step noisy GDP $\mu$-audit ($\sigma=2.0$, 300 trials/side, Clopper-Pearson 95% LB, Holm-Bonferroni, carry-over audit) | `python scripts/run_mu_audit.py --device cuda:0 --out results/mu_audit.json` |
| **Figure 3**, **Table 7**, **Table 8** | End-to-end DP-SGD prompt fine-tuning on full SST-2 ($B=1000$) and QNLI ($B=2000$ and $B=256$), trajectory sensitivity probes, $\varepsilon$/LR sweeps, noise-matched controls, Steinke canary audits | `python scripts/run_finetuning.py --device cuda:0 --out results/finetuning_results.json` |
| **Table 1** (shipped `--attention_only`), **Table 2** (shipped & Opacus controls), **Figure 3b** & **Table 7** (unshared BERT control & exact Step-1 PRV $\varepsilon_1$) | Shipped `--attention_only` (`Attn-QV`) matrix/$\mu$-audit/training, matched-auto + stock Opacus controls, unshared BERT-base control, and exact Step-1 PRV computation (requires `results/finetuning_results.json`) | `python scripts/run_shipped_hardening.py --device cuda:0 --training-json results/finetuning_results.json --out results/shipped_hardening.json` |
| **Table 3**, **Table 4** (ALBERT-large length-64 cost) | Single-GPU (24 GB) peak VRAM, throughput, and max non-OOM batch size (Opacus hooks vs. Exact Ghost) | `python scripts/run_systems_benchmark.py --device cuda:0 --out results/systems_benchmark_24gb.json` |
| **Figure 1(c)** | Empirical regime map (measured ALBERT sensitivity vs. cosine fidelity) | `python scripts/plot_fig1_panel_c.py --results-dir results --out artifacts/figures/fig1_panel_c.png` |
| **Figures 2–3** & LaTeX macro table | Regenerate PDF/PNG figures and verified `values.tex` macros from JSON outputs | `python scripts/build_paper_artifacts.py --results-dir results --out-dir artifacts` |

## Notes on Determinism, Library Versions, and Auditing Scope

1. **Pinned versions & forward-swap compatibility**: Audited on `torch==2.6.0`, `transformers==4.54.1`, `fastDP==2.0.0`, and `opacus==1.6.0`. Under `transformers==4.54.1`, `fastDP 2.0.0`'s outdated model-specific forward swap raises a `cache_position` `TypeError`; `run_ecosystem_audit.py` disables only that forward swap for `GPT-2`, `OPT-125M`, and `T5-small` (and `minimal_reproducers.py` does so for `GPT-2`), leaving all fastDP clipping hooks untouched, while `SmolLM2` and `Qwen2.5` reproduce tied-embedding breaches unmodified.
2. **Dropout control**: All noiseless sensitivity diagnostics and per-step $\mu$-audits explicitly disable `nn.Dropout` modules and functional float dropout attributes (`disable_all_dropout`).
3. **Gradient accumulation compatibility**: When deploying `FailClosedSharingGuard` with gradient accumulation, invoke `guard.reset_step()` at the start of each micro-batch forward pass.
4. **Subsampling assumption**: End-to-end training scripts follow the shuffled-batch training loops shipped in `fastDP` and `Opacus` under identical batch orderings; exact Step-1 PRV and full-run RDP accounting use Poisson subsampling at rate $q = B/N$.
