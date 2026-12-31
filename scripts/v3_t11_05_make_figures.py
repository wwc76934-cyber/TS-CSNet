"""Generate Publication-Grade Figures for TS-T11 Full-DEV Dual-Track Reports (`outputs/v3_research/t11/figures/`)."""

from __future__ import annotations

import json
from pathlib import Path
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from tscs_alpha.v3.paths import t11_out_dir

plt.rcParams["font.sans-serif"] = ["DejaVu Sans", "SimHei", "Microsoft YaHei", "Arial"]
plt.rcParams["axes.unicode_minus"] = False


def main() -> None:
    fig_dir = t11_out_dir("figures")

    # Fig 1: Full-DEV B0-B6 Fundamental Prediction (MD&A Track 1 + IR Track 2)
    b_csv = t11_out_dir("fundamentals") / "t11_full_dev_benchmarks_b0_b6.csv"
    if b_csv.exists():
        df = pd.read_csv(b_csv)
        fig, axes = plt.subplots(1, 2, figsize=(13.5, 5.2), dpi=160)
        for ax, (tr, tgt, ttl) in zip(axes, [
            ("T11_TRACK1_FULL_DEV_MDA", "f1_sq_deduct_np_yoy_scaled", "Track 1 Full-DEV MD&A: Next-Q Deducted NP RankIC"),
            ("T11_TRACK2_FULL_DEV_IR_HIST", "f1_sq_rev_yoy", "Track 2 Full-DEV IR PIT-History: Next-Q Revenue RankIC"),
        ]):
            sub = df[(df["track"] == tr) & (df["target"] == tgt)].dropna(subset=["value"]).sort_values("value")
            if len(sub) == 0:
                continue
            y = np.arange(len(sub))
            cols = ["#dc2626" if ("LLM" in m or "B4" in m or "B5" in m) else ("#2563eb" if "B0_" in m else "#64748b") for m in sub["model"]]
            ax.barh(y, sub["value"] * 100.0, color=cols, alpha=0.88)
            lo = (sub["value"] - sub["ci_lo"]).clip(lower=0) * 100.0
            hi = (sub["ci_hi"] - sub["value"]).clip(lower=0) * 100.0
            ax.errorbar(sub["value"] * 100.0, y, xerr=[lo, hi], fmt="none", ecolor="#111827", elinewidth=1.0, capsize=2.5)
            ax.axvline(0, color="#111827", lw=1.0)
            ax.set_yticks(y)
            ax.set_yticklabels(sub["model"], fontsize=8.0)
            ax.set_xlabel("RankIC (%) with Firm-Clustered 95% CI")
            ax.set_title(ttl, fontsize=9.8, fontweight="bold")
            ax.grid(axis="x", alpha=0.25)
        fig.suptitle("TS-T11 Full-DEV (2016-2021 WF): Competing Benchmark B0-B6 Fundamental Prediction", fontsize=11.5, fontweight="bold")
        fig.tight_layout()
        fig.savefig(fig_dir / "fig1_t11_full_dev_b0_b6_fundamentals.png")
        plt.close(fig)

    # Fig 2: Subgroup Stability (SSE vs SZSE, 2016-2018 vs 2019-2021, PDF vs DOCX vs DOC)
    sg_csv = t11_out_dir("fundamentals") / "t11_full_dev_subgroup_stability.csv"
    if sg_csv.exists():
        dfs = pd.read_csv(sg_csv)
        sub = dfs[dfs["target"] == "f1_sq_deduct_np_yoy_scaled"].dropna(subset=["rank_ic"])
        if len(sub) > 0:
            fig, ax = plt.subplots(figsize=(10.5, 4.8), dpi=160)
            labels = [f"{r.track.replace('T11_TRACK1_FULL_DEV_','MD&A: ').replace('T11_TRACK2_FULL_DEV_','IR: ')}\n{r.subgroup}" for r in sub.itertuples(index=False)]
            x = np.arange(len(sub))
            ax.bar(x - 0.18, sub["rank_ic"] * 100.0, width=0.35, color="#2563eb", label="Raw RankIC (%)")
            ax.bar(x + 0.18, sub["partial_ic"].fillna(0.0) * 100.0, width=0.35, color="#dc2626", label="Partial RankIC (Ctrl B0, %)")
            ax.axhline(0, color="#111827", lw=1.0)
            ax.set_xticks(x)
            ax.set_xticklabels(labels, fontsize=7.5, rotation=20, ha="right")
            ax.set_ylabel("RankIC (%)")
            ax.set_title("TS-T11 Full-DEV Subgroup Stability (Exchange / Period / File Format) on Next-Q Deducted NP", fontsize=10.5, fontweight="bold")
            ax.grid(axis="y", alpha=0.25)
            ax.legend()
            fig.tight_layout()
            fig.savefig(fig_dir / "fig2_t11_subgroup_stability.png")
            plt.close(fig)

    # Fig 3: Portfolio Fusion IR & 20-Seed Matched Placebo Distribution
    p_csv = t11_out_dir("portfolio") / "t11_portfolio_fusion_ledger_2016_2021.csv"
    pl_csv = t11_out_dir("portfolio") / "t11_20seed_matched_placebos.csv"
    if p_csv.exists() and pl_csv.exists():
        dfp = pd.read_csv(p_csv)
        dfpl = pd.read_csv(pl_csv)
        fig, axes = plt.subplots(1, 2, figsize=(13.0, 5.0), dpi=160)
        # Left: Strategy IR vs Turnover scatter/bar
        y = np.arange(len(dfp))
        cols = ["#374151" if f in ("BASELINE", "T09_CANDIDATE") else ("#dc2626" if f == "F4_MULTIMODAL" else "#2563eb") for f in dfp["Family"]]
        axes[0].barh(y, dfp["IR"], color=cols, alpha=0.88)
        axes[0].axvline(dfp.loc[dfp["Strategy"] == "F0_B0_Prime_T09", "IR"].iloc[0], color="#111827", ls="--", lw=1.4, label="F0 B0_Prime")
        axes[0].axvline(dfp.loc[dfp["Strategy"] == "F0_Plus_P2_TitleRules", "IR"].iloc[0], color="#d97706", ls=":", lw=1.8, label="F0 + P2")
        axes[0].set_yticks(y)
        axes[0].set_yticklabels(dfp["Strategy"], fontsize=7.8)
        axes[0].set_xlabel("2016-2021 WF Information Ratio (IR)")
        axes[0].set_title("Pre-Registered Low-DoF Portfolio Fusion IR Comparison", fontsize=9.8, fontweight="bold")
        axes[0].grid(axis="x", alpha=0.25)
        axes[0].legend(fontsize=8)

        # Right: 20-Seed Matched Placebo Distribution for F4a & F4d
        axes[1].hist(dfpl["pl_dualtext_ir"], bins=8, alpha=0.65, color="#60a5fa", edgecolor="white", label="20-Seed Random DualText (vs F0)")
        axes[1].hist(dfpl["pl_p2_dualtext_ir"], bins=8, alpha=0.65, color="#fbbf24", edgecolor="white", label="20-Seed Random P2+DualText (vs P2)")
        f4a_ir = dfp.loc[dfp["Strategy"] == "F4a_DualText_MDA10_IR10", "IR"].iloc[0]
        f4d_ir = dfp.loc[dfp["Strategy"] == "F4d_P2_Plus_DualText_MDA10_IR10", "IR"].iloc[0]
        axes[1].axvline(f4a_ir, color="#1d4ed8", lw=2.3, label=f"F4a DualText (IR={f4a_ir:.4f})")
        axes[1].axvline(f4d_ir, color="#b91c1c", lw=2.3, label=f"F4d P2+DualText (IR={f4d_ir:.4f})")
        axes[1].set_xlabel("Information Ratio (IR)")
        axes[1].set_ylabel("Seed Count")
        axes[1].set_title("20-Seed Matched Coverage Permutation Placebos", fontsize=9.8, fontweight="bold")
        axes[1].grid(alpha=0.25)
        axes[1].legend(fontsize=7.8)
        fig.suptitle("TS-T11-04: Pre-Registered Portfolio Fusion & 20-Seed Placebo Verification (2016-2021 DEV)", fontsize=11.5, fontweight="bold")
        fig.tight_layout()
        fig.savefig(fig_dir / "fig3_t11_portfolio_fusion_and_placebos.png")
        plt.close(fig)

    print(f"Saved TS-T11 figures under {fig_dir}", flush=True)


if __name__ == "__main__":
    main()
