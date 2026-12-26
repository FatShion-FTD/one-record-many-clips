# One Record, Many Clips: Silent Failures of DP-SGD Engines under Weight Sharing

Anonymous code release accompanying the submission *"One Record, Many Clips: Silent Failures of DP-SGD Engines under Weight Sharing"*.

Hook-based differentially private SGD (DP-SGD) engines such as `fastDP 2.0.0` assume that each trainable module executes once per step. Architectural weight sharing breaks this invariant across four common NLP topologies: tied input-output embeddings (`BERT`, `DistilBERT`, `GPT-2`, `SmolLM2`, `Qwen2.5`, `T5`), cross-layer shared transformers (`ALBERT`), Siamese bi-encoders (`BERT`, `RoBERTa`), and recurrent-depth looped LLMs (`Ouro-1.4B`, `Parcae-1.3B`).

This repository provides:
- **Exact shared-parameter ghost clipping primitives** (`src/dp_shared/exact_ghost.py`):
  - `ExactDPTiedGhost`: zero-materialization $O(B(L_{\mathrm{emb}}+L_{\mathrm{head}})^2 + B(L_{\mathrm{emb}}+L_{\mathrm{head}})d)$ exact per-example clipping for arbitrary $k$-way tied vocabulary embeddings (including `T5` 3-invocation aliased embeddings).
  - `ExactDPLoopedGhost` (`ExactDPLoopedGhostLinear`) and `ExactDPLoRALinear`: exact cross-pass Gram ghost clipping and exact single-pass LoRA accumulation for $R$-pass recurrent layers (`ALBERT`, Siamese encoders, looped LLMs).
- **Drop-in fail-closed guard** (`src/dp_shared/guard.py`): `FailClosedSharingGuard` pairs an attachment-time `Parameter.data_ptr` shared-storage check with a per-step forward invocation counter (`reset_step()` for gradient-accumulation compatibility) to halt silent aliasing or module reuse before the first private update.
- **Trace-based block-head detector** (`src/dp_shared/predictor.py`): `predict_fastdp_outcome` predicts fastDP 2.0.0 execution outcomes (`EXACT`, `CRASH`, `SILENT_CORRUPT_ONLY`, `SILENT_BREACH`, and cross-step carry-over) from module registration order and one standard forward/backward trace.
- **Complete audit, training, and benchmarking scripts** (`scripts/`): minimal reproducers, 4-corpus diagnostic matrix, tied-decoder and looped-LLM ecosystem audit, per-step noisy GDP $\mu$-audit, end-to-end SST-2/QNLI fine-tuning + Step-1 PRV accounting, 24 GB single-GPU systems benchmark, and figure/macro generation.

## Repository Layout

```text
one-record-many-clips/
├── README.md
├── REPRODUCE.md                      # Paper Table/Figure-to-command reproduction map
├── LICENSE                           # MIT License (Anonymous Authors)
├── pyproject.toml
├── requirements.txt
├── src/dp_shared/
│   ├── __init__.py                   # Public API exports
│   ├── exact_ghost.py                # ExactDPTiedGhost, ExactDPLoopedGhost, ExactDPLoRALinear, PRV/RDP/GDP & Steinke helpers
│   ├── guard.py                      # FailClosedSharingGuard
│   ├── predictor.py                  # Trace-based block-head detector (predict_fastdp_outcome)
│   ├── audit_utils.py                # Four-corpus loaders, shipped recipe builders, exact-autograd oracle & engine probes
│   └── looped_models.py              # Self-contained Ouro-1.4B and Parcae-1.3B loaders
├── scripts/
│   ├── minimal_reproducers.py        # Fast standalone reproducers (CPU synthetic & pretrained HF)
│   ├── run_diagnostic_matrix.py      # 4-corpus diagnostic matrix, R-sweep, carry-over, remove-one, detector & guard suite
│   ├── run_ecosystem_audit.py        # Tied decoder LLMs (GPT-2, SmolLM2, Qwen2.5, OPT, T5) & looped LLMs (Ouro, Parcae)
│   ├── run_mu_audit.py               # Per-step noisy GDP mu-audit + Clopper-Pearson 95% LB + Holm-Bonferroni
│   ├── run_finetuning.py             # End-to-end SST-2/QNLI DP-SGD prompt fine-tuning + trajectory probes + canary audit
│   ├── run_shipped_hardening.py      # Shipped --attention_only audit/training, Opacus controls, & exact Step-1 PRV
│   ├── run_systems_benchmark.py      # Single-GPU (24 GB) VRAM, throughput, and Max-B benchmark
│   ├── plot_fig1_panel_c.py          # Renders Figure 1(c) empirical regime map from JSON outputs
│   └── build_paper_artifacts.py      # Generates Figures 2-3 and verified LaTeX macros from JSON outputs
├── results/                          # Recorded numeric summary JSONs reproducing all 447 paper numbers & Figures 1(c), 2-3
└── tests/
    └── test_cpu_smoke.py             # Fast CPU-only unit, CLI, and artifact-regeneration tests
```

## Installation

Python 3.11+ is recommended (audited on `torch==2.6.0`, `transformers==4.54.1`, `fastDP==2.0.0`, and `opacus==1.6.0`):

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
pip install -e ".[dev]"
```

For the optional `Parcae-1.3B` looped-LLM benchmark rows, install the upstream `parcae` package:

```bash
pip install "git+https://github.com/sandyresearch/parcae.git@4b86c2a34f6e8ca40d2f5e0bd3fc7925bf3db062"
```

## Quick Verification (CPU Only, < 20 Seconds)

Verify syntax, exact ghost identities (`< 1e-5` relative error), fail-closed guard behavior, trace-based block-head detection, probe utilities, and synthetic fastDP overrun reproduction without downloading pretrained weights or requiring a GPU:

```bash
pytest -q tests/test_cpu_smoke.py
python scripts/minimal_reproducers.py --synthetic-only
python scripts/build_paper_artifacts.py --results-dir results --out-dir artifacts
python scripts/plot_fig1_panel_c.py --results-dir results --out artifacts/figures/fig1_panel_c.png
```

## Using the Remediation Primitives

### 1. Drop-In Fail-Closed Guard for `fastDP`

```python
from dp_shared import FailClosedSharingGuard

guard = FailClosedSharingGuard(model)  # raises ValueError immediately on tied/aliased weights
for batch in dataloader:
    guard.reset_step()                 # call per micro-batch/step (supports gradient accumulation)
    loss = model(**batch).loss         # raises ValueError before update if any trainable module runs >1x
    loss.backward()
    optimizer.step()
guard.remove()
```

### 2. Zero-Materialization Exact Tied & Looped Ghost Clipping

```python
import torch
from dp_shared import ExactDPTiedGhost, ExactDPLoopedGhost

C = 1.0  # per-example L2 clipping bound

# Tied input/output vocabulary matrix (2-way GPT-2/SmolLM2/Qwen2.5 or 3-way aliased T5):
tied_ghost = ExactDPTiedGhost(model.get_input_embeddings(), model.get_output_embeddings(), loss_scale=B)
tied_ghost.start_capture()
loss = model(**batch).loss
loss.backward()
sq_norms = tied_ghost.per_sample_sq_norm()                              # shape [B], exact to < 1e-5
clip_factors = torch.clamp(C / sq_norms.sqrt().clamp(min=1e-12), max=1.0)
clipped_grad = tied_ghost.accumulate_clipped_grad(clip_factors)
tied_ghost.remove()

# Multi-pass recurrent linear module (e.g., ALBERT cross-layer block):
loop_ghost = ExactDPLoopedGhost(shared_linear, loss_scale=B)
loop_ghost.start_capture()
loss = model(**batch).loss
loss.backward()
sq_norms = loop_ghost.per_sample_sq_norm()
clip_factors = torch.clamp(C / sq_norms.sqrt().clamp(min=1e-12), max=1.0)
grad_w, grad_b = loop_ghost.accumulate_clipped_grad(clip_factors)
loop_ghost.remove()
```

See [REPRODUCE.md](REPRODUCE.md) for exact commands mapping every table and figure in the paper to the scripts in `scripts/`.
