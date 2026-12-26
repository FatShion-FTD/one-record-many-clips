#!/usr/bin/env python3
"""Render Figure 1 Panel (c): Empirical Regime Map (Measured ALBERT Sensitivity vs. Cosine Fidelity)."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]

INK = {
    "primary": "#14213F",
    "secondary": "#22355E",
    "grid": "#B9C9D9",
    "bg_cool": "#E8EEF3",
    "bg_warm": "#F7EFE2",
}
COLORS = {
    "red": "#E8554A",
    "blue": "#2D7FD3",
    "wine": "#A63D55",
    "amber": "#F29A4A",
}


def main() -> None:
    parser = argparse.ArgumentParser(description="Render Figure 1(c) empirical regime map from JSON outputs.")
    parser.add_argument("--results-dir", type=str, default=str(ROOT / "results"))
    parser.add_argument("--out", type=str, default=str(ROOT / "artifacts/figures/fig1_panel_c.png"))
    args = parser.parse_args()

    results_dir = Path(args.results_dir)
    out_path = Path(args.out)

    mpl.rcParams.update({
        "font.family": "serif",
        "font.serif": ["Times New Roman", "Liberation Serif", "Nimbus Roman", "DejaVu Serif"],
        "mathtext.fontset": "stix",
        "font.size": 11.2,
        "axes.labelsize": 11.8,
        "xtick.labelsize": 10.8,
        "ytick.labelsize": 10.8,
        "text.color": INK["primary"],
        "axes.labelcolor": INK["primary"],
        "axes.edgecolor": INK["secondary"],
        "xtick.color": INK["secondary"],
        "ytick.color": INK["secondary"],
        "axes.spines.top": False,
        "axes.spines.right": False,
    })

    m = json.loads((results_dir / "diagnostic_matrix.json").read_text())
    h = json.loads((results_dir / "shipped_hardening.json").read_text())

    rows = []
    for r in m["A1_A2"]["albert_full_grid"]:
        if r.get("fn") == "automatic" and r.get("head") == "seq_cls" and r.get("sens_med") is not None and r.get("cos_vs_raw") is not None:
            rows.append(r)
    for r in h["qv_only_matrix"]:
        if r.get("fn") == "automatic" and r.get("head") == "seq_cls" and r.get("sens_med") is not None and r.get("cos_vs_raw") is not None:
            rows.append(r)

    corrupt_c = [r for r in rows if r["status"] == "SILENT_CORRUPT_ONLY"]
    breach_corr = [r for r in rows if r["status"] == "SILENT_BREACH_CORRUPTED"]
    breach_align = [r for r in rows if r["status"] == "SILENT_BREACH_ALIGNED"]
    qv_pts = [r for r in breach_corr if r.get("recipe") == "qv_only_shipped" and r.get("style") == "all-layer"]
    other_corr = [r for r in breach_corr if r not in qv_pts]

    fig, ax = plt.subplots(figsize=(5.1, 2.75), dpi=600)
    fig.patch.set_alpha(0.0)
    ax.set_facecolor("white")

    ax.axvspan(1.0, 14.0, color=INK["bg_warm"], alpha=0.85, zorder=0)
    ax.axvspan(0.65, 1.0, color=INK["bg_cool"], alpha=0.35, zorder=0)
    ax.axvline(1.0, color=INK["secondary"], linestyle="--", linewidth=1.3, zorder=2)
    ax.axhline(0.85, color=INK["secondary"], linestyle=":", linewidth=1.1, alpha=0.85, zorder=2)
    ax.grid(True, which="major", color=INK["grid"], linestyle="--", linewidth=0.6, alpha=0.65, zorder=1)

    ax.scatter([r["sens_med"] for r in corrupt_c], [r["cos_vs_raw"] for r in corrupt_c],
               s=50, marker="s", color=COLORS["amber"], edgecolor=INK["primary"], linewidth=0.7, alpha=0.92, zorder=4)
    ax.scatter([r["sens_med"] for r in other_corr], [r["cos_vs_raw"] for r in other_corr],
               s=40, marker="o", color=COLORS["red"], edgecolor=COLORS["wine"], linewidth=0.55, alpha=0.58, zorder=4)
    ax.scatter([r["sens_med"] for r in qv_pts], [r["cos_vs_raw"] for r in qv_pts],
               s=86, marker="o", color=COLORS["red"], edgecolor=INK["primary"], linewidth=1.2, zorder=6)
    ax.scatter([r["sens_med"] for r in breach_align], [r["cos_vs_raw"] for r in breach_align],
               s=76, marker="^", color=COLORS["wine"], edgecolor=INK["primary"], linewidth=0.9, zorder=6)
    ax.scatter([1.0], [1.0], s=175, marker="*", color=COLORS["blue"], edgecolor=INK["primary"], linewidth=0.9, zorder=7)

    ax.text(1.13, 1.01, "Exact DP-SGD", fontsize=11.4, fontweight="bold", color=COLORS["blue"], va="center", ha="left")
    ax.text(1.13, 0.90, "(Opacus / Ghost)", fontsize=10.8, color=INK["secondary"], va="center", ha="left")
    ax.text(0.92, 0.61, "Corrupt\n" + r"$(\leq C)$", fontsize=11.0, fontweight="bold", color="#B86B1A", ha="right", va="center")
    ax.text(5.3, 1.01, "Aligned Breach (DP-BiTFiT)", fontsize=11.2, fontweight="bold", color=COLORS["wine"], ha="center", va="bottom")
    ax.text(13.5, 0.87, r"$\cos = 0.85$", fontsize=10.4, style="italic", color=INK["secondary"], ha="right", va="bottom")
    ax.text(5.0, 0.57, "Corrupted Breach", fontsize=11.4, fontweight="bold", color=COLORS["red"], ha="center", va="bottom")
    ax.text(5.0, 0.47, "Attn-QV & multi-pass", fontsize=10.8, color=INK["secondary"], ha="center", va="top")

    qv_sorted = sorted(qv_pts, key=lambda x: x["sens_med"])
    qv_base, qv_large = qv_sorted[0], qv_sorted[-1]
    ax.annotate("Attn-QV", xy=(qv_large["sens_med"], qv_large["cos_vs_raw"]),
                xytext=(8.2, 0.34), fontsize=11.0, fontweight="bold", color=INK["primary"], ha="left", va="center",
                arrowprops=dict(arrowstyle="->", color=INK["primary"], lw=1.05, shrinkA=1, shrinkB=4))
    ax.annotate("", xy=(qv_base["sens_med"], qv_base["cos_vs_raw"]), xytext=(8.15, 0.33),
                arrowprops=dict(arrowstyle="->", color=INK["primary"], lw=0.9, ls="--", shrinkA=2, shrinkB=5))
    ax.text(1.07, 0.04, r"Breach $(\rho > 1)$", fontsize=11.0, style="italic", color="#9E6A3A", ha="left", va="bottom")

    ax.set_xscale("log", base=2)
    ax.set_xlim(0.60, 14.0)
    ax.set_ylim(-0.02, 1.13)
    ax.set_xticks([1, 2, 4, 8, 12])
    ax.get_xaxis().set_major_formatter(mpl.ticker.ScalarFormatter())
    ax.set_xticks([], minor=True)
    ax.set_yticks([0.0, 0.2, 0.4, 0.6, 0.8, 1.0])
    ax.set_xlabel(r"Realized Sensitivity $\rho = \|\Delta_i\|_2 / C_{\mathrm{eff}}$ (log scale)", labelpad=3)
    ax.set_ylabel(r"Cosine $\cos(\Delta_i, g_i)$", labelpad=3)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    plt.tight_layout(pad=0.3)
    fig.savefig(out_path, dpi=600, transparent=True)
    plt.close(fig)
    print(f"Saved Figure 1(c) -> {out_path}")


if __name__ == "__main__":
    main()
