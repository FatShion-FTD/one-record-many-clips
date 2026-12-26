"""CPU-only verification and unit test suite for dp_shared and all release scripts."""

from __future__ import annotations

import ast
import subprocess
import sys
from pathlib import Path

import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from dp_shared import (  # noqa: E402
    ExactDPLoopedGhost,
    ExactDPLoopedGhostLinear,
    ExactDPLoRALinear,
    ExactDPTiedGhost,
    FailClosedSharingGuard,
    fdp_clt_epsilon,
    opacus_rdp_epsilon,
    p_value_DP_audit,
    predict_fastdp_outcome,
)
from dp_shared.audit_utils import probe_fastdp_cell, probe_opacus_mode  # noqa: E402


def test_all_python_files_parse_cleanly() -> None:
    """Verify valid Python syntax across every file without writing .pyc bytecode."""
    py_files = sorted(
        list((ROOT / "src").rglob("*.py"))
        + list((ROOT / "scripts").rglob("*.py"))
        + list((ROOT / "tests").rglob("*.py"))
    )
    assert len(py_files) >= 15
    for p in py_files:
        ast.parse(p.read_text(encoding="utf-8"), filename=str(p))


def test_exact_tied_ghost_2way_and_3way_aliasing() -> None:
    torch.manual_seed(42)
    V, d, B, L_enc, L_dec = 80, 16, 4, 9, 7
    shared_emb = nn.Embedding(V, d)
    lm_head = nn.Linear(d, V, bias=False)
    lm_head.weight = shared_emb.weight
    proj = nn.Linear(d, d)

    enc_ids = torch.randint(0, V, (B, L_enc))
    dec_ids = torch.randint(0, V, (B, L_dec))
    tgt_ids = torch.randint(0, V, (B, L_dec))

    def fwd_loss(e_ids, d_ids, t_ids):
        he = shared_emb(e_ids).mean(dim=1, keepdim=True)
        hd = proj(shared_emb(d_ids) + he)
        logits = lm_head(hd)
        return F.cross_entropy(logits.reshape(-1, V), t_ids.reshape(-1))

    ref_grads = []
    for b in range(B):
        loss_b = fwd_loss(enc_ids[b : b + 1], dec_ids[b : b + 1], tgt_ids[b : b + 1])
        (gw,) = torch.autograd.grad(loss_b, (shared_emb.weight,))
        ref_grads.append(gw.detach().clone())
    ref_norms = torch.tensor([g.norm().item() for g in ref_grads])

    ghost = ExactDPTiedGhost([shared_emb, shared_emb], lm_head, loss_scale=float(B))
    ghost.start_capture()
    shared_emb.zero_grad()
    proj.zero_grad()
    fwd_loss(enc_ids, dec_ids, tgt_ids).backward()
    got_norms = ghost.per_sample_sq_norm().sqrt()
    rel_norm_err = ((got_norms - ref_norms).abs() / ref_norms.clamp(min=1e-8)).max().item()
    assert rel_norm_err < 1e-5, f"Tied ghost norm rel err too high: {rel_norm_err}"

    C = 0.25
    factors = (C / ref_norms.clamp(min=C)).to(got_norms.dtype)
    expected_sum = sum(factors[b] * ref_grads[b] for b in range(B))
    got_sum = ghost.accumulate_clipped_grad(factors)
    rel_grad_err = ((got_sum - expected_sum).norm() / expected_sum.norm().clamp(min=1e-8)).item()
    ghost.remove()
    assert rel_grad_err < 1e-5, f"Tied ghost clipped grad sum rel err too high: {rel_grad_err}"


def test_exact_looped_ghost_linear_and_lora() -> None:
    torch.manual_seed(7)
    B, L, d, R = 4, 8, 16, 4
    layer = nn.Linear(d, d, bias=True)
    x = torch.randn(B, L, d)

    def run_loop(inp):
        h = inp
        for _ in range(R):
            h = h + 0.3 * torch.tanh(layer(h))
        return h.pow(2).mean()

    ref_w, ref_b = [], []
    for b in range(B):
        gw, gb = torch.autograd.grad(run_loop(x[b : b + 1]), (layer.weight, layer.bias))
        ref_w.append(gw.detach().clone())
        ref_b.append(gb.detach().clone())
    ref_norms = torch.tensor([(gw.pow(2).sum() + gb.pow(2).sum()).sqrt().item() for gw, gb in zip(ref_w, ref_b)])

    assert ExactDPLoopedGhost is ExactDPLoopedGhostLinear
    ghost = ExactDPLoopedGhost(layer, loss_scale=float(B))
    ghost.start_capture()
    layer.zero_grad()
    run_loop(x).backward()
    got_norms = ghost.per_sample_sq_norm().sqrt()
    rel_err = ((got_norms - ref_norms).abs() / ref_norms.clamp(min=1e-8)).max().item()
    assert rel_err < 1e-5, f"Looped ghost norm rel err: {rel_err}"

    factors = torch.tensor([0.5, 0.25, 1.0, 0.75])
    gw_sum, gb_sum = ghost.accumulate_clipped_grad(factors)
    exp_w = sum(factors[b] * ref_w[b] for b in range(B))
    exp_b = sum(factors[b] * ref_b[b] for b in range(B))
    assert ((gw_sum - exp_w).norm() / exp_w.norm().clamp(min=1e-8)).item() < 1e-5
    assert ((gb_sum - exp_b).norm() / exp_b.norm().clamp(min=1e-8)).item() < 1e-5
    ghost.remove()

    base = nn.Linear(d, d, bias=False)
    lora = ExactDPLoRALinear(base, r=4, alpha=8.0, mode="tied", n_steps=R)
    nn.init.normal_(lora.B, std=0.1)

    def run_lora(inp, capture=False):
        lora.reset_microbatch(capture=capture)
        h = inp
        for _ in range(R):
            h = h + 0.2 * torch.tanh(lora(h))
        return h.pow(2).mean()

    ref_A, ref_B = [], []
    for b in range(B):
        gA, gB = torch.autograd.grad(run_lora(x[b : b + 1], capture=False), (lora.A, lora.B))
        ref_A.append(gA.detach().clone())
        ref_B.append(gB.detach().clone())
    run_lora(x, capture=True).backward()
    got = dict(lora.iter_param_and_per_sample_grad())
    assert ((got[lora.A] * B - torch.stack(ref_A)).norm() / torch.stack(ref_A).norm().clamp(min=1e-8)).item() < 1e-5
    assert ((got[lora.B] * B - torch.stack(ref_B)).norm() / torch.stack(ref_B).norm().clamp(min=1e-8)).item() < 1e-5


def test_fail_closed_sharing_guard_blocks_hazards_and_subclasses() -> None:
    # 1. Tied weights blocked at attach time
    class Tied(nn.Module):
        def __init__(self):
            super().__init__()
            self.emb = nn.Embedding(32, 8)
            self.head = nn.Linear(8, 32, bias=False)
            self.head.weight = self.emb.weight

    with pytest.raises(ValueError, match="Tied parameter"):
        FailClosedSharingGuard(Tied())

    # 2. Multi-pass looped nn.Linear subclass blocked on second call in one forward pass
    class CustomLinear(nn.Linear):
        pass

    class LoopedSubclass(nn.Module):
        def __init__(self):
            super().__init__()
            self.lin = CustomLinear(8, 8)

        def forward(self, x):
            return self.lin(self.lin(x))

    m_loop = LoopedSubclass()
    guard = FailClosedSharingGuard(m_loop)
    try:
        with pytest.raises(ValueError, match="invoked 2 times"):
            m_loop(torch.randn(2, 8))
    finally:
        guard.remove()

    # 3. Unshared model allowed across multiple steps when reset_step() is called
    m_unsh = nn.Sequential(nn.Linear(8, 8), nn.ReLU(), nn.Linear(8, 4))
    guard_ok = FailClosedSharingGuard(m_unsh)
    try:
        for _ in range(3):
            guard_ok.reset_step()
            out = m_unsh(torch.randn(2, 8))
            assert out.shape == (2, 4)
    finally:
        guard_ok.remove()


def test_probe_fastdp_and_opacus_runtime_on_cpu() -> None:
    """Exercise probe_fastdp_cell and probe_opacus_mode end-to-end on CPU to verify imports and outputs."""
    torch.manual_seed(0)

    class TinyUnshared(nn.Module):
        def __init__(self):
            super().__init__()
            self.l1 = nn.Linear(8, 8)
            self.l2 = nn.Linear(8, 4)

        def forward(self, x):
            return self.l2(torch.relu(self.l1(x))).pow(2).sum()

    batches = [("synth", {"x": torch.randn(1, 8)}) for _ in range(2)]
    res_f = probe_fastdp_cell(
        model_builder=TinyUnshared,
        corpus_batches=batches,
        clipping_style="all-layer",
        clipping_fn="automatic",
        device="cpu",
        C=1.0,
        n_ref=2,
        forward_fn=lambda m, b: m(b["x"]),
    )
    assert res_f["outcome_4way"] == "EXACT"
    assert res_f["predictor_match"] is True
    assert res_f["sens_max"] <= 1.01

    res_o = probe_opacus_mode(
        model_builder=TinyUnshared,
        batches=batches,
        mode="hooks",
        device="cpu",
        C=1.0,
        forward_fn=lambda m, b: m(b["x"]),
    )
    assert res_o["sens_max"] <= 1.01
    assert res_o["rel_err_vs_exact"] < 1e-4


def test_static_predictor_and_accountant_helpers() -> None:
    class Unshared(nn.Module):
        def __init__(self):
            super().__init__()
            self.l1 = nn.Linear(8, 8)
            self.l2 = nn.Linear(8, 4)

        def forward(self, x):
            return self.l2(torch.relu(self.l1(x))).pow(2).mean()

    res_u = predict_fastdp_outcome(
        Unshared(), {"x": torch.randn(1, 8)}, "all-layer", "automatic", forward_fn=lambda m, b: m(b["x"])
    )
    assert res_u["predicted_class"] == "EXACT"
    assert res_u["predicted_carryover"] is False

    eps_rdp, alpha_opt = opacus_rdp_epsilon(q=0.01, sigma=1.0, steps=100, delta=1e-5)
    eps_gdp = fdp_clt_epsilon(q=0.01, sigma=1.0, steps=100, delta=1e-5)
    assert eps_rdp > 0.0 and alpha_opt > 1.0 and eps_gdp > 0.0

    p_null = p_value_DP_audit(m=1000, r=200, v=100, eps=0.0, delta=1e-5)
    assert 0.4 <= p_null <= 1.0


def test_minimal_reproducers_synthetic_cli() -> None:
    proc = subprocess.run(
        [sys.executable, str(ROOT / "scripts/minimal_reproducers.py"), "--synthetic-only"],
        capture_output=True,
        text=True,
        check=True,
    )
    assert "ExactDPTiedGhost" in proc.stdout
    assert "ExactDPLoopedGhost" in proc.stdout
    assert "FailClosedSharingGuard" in proc.stdout


@pytest.mark.parametrize(
    "script_name",
    [
        "minimal_reproducers.py",
        "run_diagnostic_matrix.py",
        "run_ecosystem_audit.py",
        "run_mu_audit.py",
        "run_finetuning.py",
        "run_shipped_hardening.py",
        "run_systems_benchmark.py",
        "plot_fig1_panel_c.py",
        "build_paper_artifacts.py",
    ],
)
def test_cli_help_executes_cleanly(script_name: str) -> None:
    proc = subprocess.run(
        [sys.executable, str(ROOT / "scripts" / script_name), "--help"],
        capture_output=True,
        text=True,
        check=True,
    )
    assert "usage:" in proc.stdout.lower()
    if script_name.startswith("run_"):
        assert "--device" in proc.stdout, f"{script_name} missing --device flag"


def test_reproduce_paper_macros_and_figures_from_recorded_results(tmp_path: Path) -> None:
    """Verify recorded summary JSONs cleanly regenerate all paper macros and Figures 1(c), 2, and 3 on CPU."""
    out_dir = tmp_path / "artifacts"
    subprocess.run(
        [
            sys.executable,
            str(ROOT / "scripts/build_paper_artifacts.py"),
            "--results-dir",
            str(ROOT / "results"),
            "--out-dir",
            str(out_dir),
        ],
        capture_output=True,
        text=True,
        check=True,
    )
    values_tex = out_dir / "values.tex"
    assert values_tex.is_file()
    macro_lines = [l for l in values_tex.read_text().splitlines() if l.startswith("\\expandafter\\newcommand")]
    assert len(macro_lines) >= 440, f"Expected >= 440 macros, got {len(macro_lines)}"
    assert (out_dir / "figures/fig2_r_dose_response.pdf").is_file()
    assert (out_dir / "figures/fig3_training_trajectory.pdf").is_file()

    fig1c = out_dir / "figures/fig1_panel_c.png"
    subprocess.run(
        [
            sys.executable,
            str(ROOT / "scripts/plot_fig1_panel_c.py"),
            "--results-dir",
            str(ROOT / "results"),
            "--out",
            str(fig1c),
        ],
        capture_output=True,
        text=True,
        check=True,
    )
    assert fig1c.is_file() and fig1c.stat().st_size > 10_000
