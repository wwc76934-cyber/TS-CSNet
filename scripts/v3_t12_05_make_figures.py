"""Generate All 14 Publication-Grade Real-Data Figures for TS-T12 (`outputs/v3_research/t12/figures/`).

Figures (strictly mapped 1-to-1 to TS-T12-J4 specification):
  fig01_t12_architecture.png              : Semantic Alpha Research & Transmission Architecture Diagram
  fig02_t12_c0_c5_control_ladder.png      : Incremental IC Across C0-C5 Control Ladder (MD&A & IR)
  fig03_t12_event_price_paths.png         : Pre/Post Event Price Reaction Path (-60d .. OpenGap .. +180d)
  fig04_t12_age_x_horizon_heatmap.png     : 2D Signal Age x Forward Horizon Partial IC Heatmap
  fig05_t12_pos_neg_decay_curves.png      : Asymmetric Positive vs Negative Semantic Decay Curves
  fig06_t12_a1_x_text_quadrants.png       : A1 x Text Four-Quadrant 60d Excess & Tail-Loss Bar Chart
  fig07_t12_l0_l13_transmission_loss.png  : L0->L13 Alpha Transmission Layer-by-Layer Retention & bps
  fig08_t12_transfer_coefficient.png      : Risk-Adjusted Transfer Coefficient (TC_diag) & Ablations
  fig09_t12_fusion_cum_excess_curves.png  : Cumulative Net Excess Return Curves (F0, P2, F4b, M1-M8)
  fig10_t12_placebo_distributions.png     : Real Signal vs Random/Matched Placebo Distributions
  fig11_t12_yearly_delta_and_risk.png     : Yearly Gross/Net Delta vs P2 & Tail Risk Comparison
  fig12_t12_2019_attribution.png          : 2019 Negative-Contribution Deep-Dive (Fresh/Stale, Dir, Stocks)
  fig13_t12_cost_turnover_sensitivity.png : Transaction Cost (0x-2x) & Turnover Sensitivity Analysis
  fig14_t12_final_decision_matrix.png     : Final Frozen Candidate Decision Scorecard & Gate Matrix
"""

from __future__ import annotations

import json
from pathlib import Path
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from tscs_alpha.v3.paths import t12_out_dir

plt.rcParams["font.sans-serif"] = ["DejaVu Sans", "SimHei", "Microsoft YaHei", "Arial"]
plt.rcParams["axes.unicode_minus"] = False

C_NAVY = "#1e3a8a"
C_BLUE = "#2563eb"
C_RED = "#dc2626"
C_AMBER = "#d97706"
C_GREEN = "#059669"
C_SLATE = "#64748b"


def _fig01_architecture(fig_dir: Path) -> None:
    fig, ax = plt.subplots(figsize=(13.5, 5.0), dpi=160)
    ax.set_xlim(0, 14)
    ax.set_ylim(0, 5.4)
    ax.axis("off")

    boxes = [
        (0.3, 3.0, 2.3, 1.7, "#dbeafe", C_NAVY, "L0-L2: PIT Semantic Inputs\n\n- 2,794 MD&A YoY Pairs\n- 4,637 SZSE IR PIT Nodes\n- Qwen3-8B-AWQ (0.00 CU)\n- Exact Trading-Day Age"),
        (3.0, 3.0, 2.4, 1.7, "#fef3c7", C_AMBER, "L3-L5: Audit & Calibration\n\n- C0-C5 Full PIT Controls\n- OOF GBDT Cross-Fitting\n- Age x Horizon Decay\n- A1 Orth + Post-Std Decay"),
        (5.8, 3.0, 2.5, 1.7, "#fee2e2", C_RED, "L6-L11: Portfolio Friction\n\n- EMA(0.30) Smoothing\n- Hysteresis (65%/35%)\n- Exact Ind Cap (1.5%)\n- Hard Beta [0.95, 1.05]\n- 20% Davis-Norman NTR"),
        (8.7, 3.0, 2.3, 1.7, "#dcfce7", C_GREEN, "L12-L13: Real Execution\n\n- Open-Only Tradability\n- Limit/Suspension Locks\n- Stamp Duty + Slippage\n- 10-Type Placebos & 2019"),
        (11.4, 3.0, 2.3, 1.7, "#f1f5f9", "#0f172a", "TS-T13 Confirm Gate\n\n- Frozen B0_Prime & P2\n- <=1 Semantic Candidate\n- 2022-2025 SEALED\n- 20.00 CU Preserved"),
    ]
    for x, y, w, h, fc, ec, txt in boxes:
        rect = mpatches.FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.12", facecolor=fc, edgecolor=ec, lw=1.8)
        ax.add_patch(rect)
        ax.text(x + w / 2, y + h / 2, txt, ha="center", va="center", fontsize=8.0, color="#0f172a", linespacing=1.25)

    for x0, x1 in [(2.72, 2.95), (5.52, 5.75), (8.42, 8.65), (11.12, 11.35)]:
        ax.annotate("", xy=(x1, 3.85), xytext=(x0, 3.85), arrowprops=dict(arrowstyle="->", lw=2.0, color="#334155"))

    # Bottom governance ribbon
    rib = mpatches.FancyBboxPatch((0.3, 0.55), 13.4, 1.65, boxstyle="round,pad=0.12", facecolor="#f8fafc", edgecolor="#94a3b8", lw=1.3, ls="--")
    ax.add_patch(rib)
    ax.text(
        7.0, 1.38,
        "TS-T12 Pre-Registered Research Governance (Commit 680e1a1 | DEV <= 2021-12-31 ONLY | 0.00 CU GPU)\n"
        "A: T11 Audit & C0-C5  |  C: Signal Half-Life (Age x Horizon)  |  D: Pos/Neg Asymmetry & A1xText 4-Quadrants\n"
        "E: L0-L13 Transfer Coefficient & Ablations  |  F/G: 4 Controls + 8 Low-DoF Fusion + 10-Type Placebos  |  H: 2019 Attribution",
        ha="center", va="center", fontsize=8.5, color="#1e293b", linespacing=1.45,
    )
    ax.set_title("TS-CSNet V3.0 (TS-T12): Financial Semantic Alpha Transmission & Validation Architecture", fontsize=12.0, fontweight="bold", pad=8)
    fig.tight_layout()
    fig.savefig(fig_dir / "fig01_t12_architecture.png")
    plt.close(fig)


def _fig02_c0_c5_controls(fig_dir: Path) -> None:
    p = t12_out_dir("audit") / "t12_a1_c0_c5_control_ladder.csv"
    if not p.exists():
        return
    df = pd.read_csv(p)
    fig, axes = plt.subplots(1, 2, figsize=(13.5, 5.2), dpi=160)
    levels = ["C0_No_Controls", "C1_T11_Orig4_MedFill_Ind", "C2_Full8_Unified_NoFill", "C3_Full8_Plus_IndFE", "C4_Full8_Plus_Ind_YM_FE", "C5a_Causal_OOF_Ridge_Full8_Ind", "C5b_Causal_OOF_GBDT_Full8"]
    short_l = ["C0\nNone", "C1\nOrig4", "C2\nFull8", "C3\n+Ind", "C4\n+Ind+YM", "C5a\nOOF-Ridge", "C5b\nOOF-GBDT"]

    # Panel A: Fundamentals (f1_sq_deduct_np)
    ax = axes[0]
    for tr, sig, lbl, col, mk in [
        ("MDA", "llm_dir_lazy_score", "MD&A DirLazy -> F1 Deduct NP", C_BLUE, "o"),
        ("MDA", "llm_new_risk_or_headwind_severity", "MD&A RiskHeadwind -> F1 Deduct NP", C_RED, "s"),
        ("IR", "llm_h_n1_spec_weighted_fwd", "IR H-T10-N1 -> F1 Deduct NP", C_GREEN, "^"),
    ]:
        sub = df[(df["track"] == tr) & (df["signal"] == sig) & (df["target"] == "f1_sq_deduct_np_yoy_scaled")].set_index("control_level")
        vals = [sub.loc[lv, "rank_ic"] * 100.0 if lv in sub.index else np.nan for lv in levels]
        ax.plot(range(len(levels)), vals, marker=mk, lw=2.2, color=col, label=lbl)
    ax.axhline(0, color="#111827", lw=1.0, ls="--")
    ax.set_xticks(range(len(levels))); ax.set_xticklabels(short_l, fontsize=8.0)
    ax.set_ylabel("Residual / Partial RankIC (%)")
    ax.set_title("A. Next-Quarter Deducted NP Across C0-C5 Controls", fontsize=10.2, fontweight="bold")
    ax.grid(alpha=0.25); ax.legend(fontsize=8.2)

    # Panel B: Stock Returns (post_ex_60d / 20d)
    ax = axes[1]
    for tr, sig, tgt, lbl, col, mk in [
        ("MDA", "llm_new_risk_or_headwind_severity", "post_ex_60d", "MD&A RiskHeadwind -> 60d Ret", C_RED, "s"),
        ("MDA", "llm_dir_lazy_score", "post_ex_60d", "MD&A DirLazy -> 60d Ret", C_BLUE, "o"),
        ("IR", "llm_forward_outlook_score", "post_ex_20d", "IR FwdOutlook -> 20d Ret", C_AMBER, "D"),
        ("IR", "llm_neg_evasiveness", "post_ex_60d", "IR NegEvasiveness -> 60d Ret", C_GREEN, "^"),
    ]:
        sub = df[(df["track"] == tr) & (df["signal"] == sig) & (df["target"] == tgt)].set_index("control_level")
        vals = [sub.loc[lv, "rank_ic"] * 100.0 if lv in sub.index else np.nan for lv in levels]
        ax.plot(range(len(levels)), vals, marker=mk, lw=2.2, color=col, label=lbl)
    ax.axhline(0, color="#111827", lw=1.0, ls="--")
    ax.set_xticks(range(len(levels))); ax.set_xticklabels(short_l, fontsize=8.0)
    ax.set_ylabel("Residual / Partial RankIC (%)")
    ax.set_title("B. Post-Disclosure Excess Returns Across C0-C5 Controls", fontsize=10.2, fontweight="bold")
    ax.grid(alpha=0.25); ax.legend(fontsize=8.2)

    fig.suptitle("TS-T12-A1: Sensitivity of Semantic Signals to Full PIT Controls, Fixed Effects & Causal OOF GBDT", fontsize=11.5, fontweight="bold")
    fig.tight_layout()
    fig.savefig(fig_dir / "fig02_t12_c0_c5_control_ladder.png")
    plt.close(fig)


def _fig03_event_price_paths(fig_dir: Path) -> None:
    p = t12_out_dir("decay_asymmetry") / "t12_c2_event_curves_and_asymmetry.csv"
    if not p.exists():
        return
    df = pd.read_csv(p)
    h_order = ["-60d..-1d", "-20d..-1d", "-10d..-1d", "-5d..-1d", "-1d", "OpenGap", "+1d", "+3d", "+5d", "+10d", "+20d", "+40d", "+60d", "+90d", "+120d", "+180d"]
    fig, axes = plt.subplots(1, 2, figsize=(13.8, 5.0), dpi=160)
    for ax, tr, sigs, ttl in [
        (axes[0], "MDA", [("MDA_NegRiskHeadwind", C_RED, "s"), ("MDA_DirLazy", C_BLUE, "o"), ("MDA_RawLazyPrices", C_SLATE, "^")], "A. Annual Report MD&A Event Path (2017-2021)"),
        (axes[1], "IR", [("IR_FwdOutlook", C_BLUE, "o"), ("IR_NegEvasiveness", C_GREEN, "s"), ("IR_LexicalRule", C_AMBER, "^")], "B. SZSE IR Q&A Event Path (2016-2021)"),
    ]:
        for sname, col, mk in sigs:
            sub = df[(df["track"] == tr) & (df["signal"] == sname)].set_index("horizon_label")
            vals = [sub.loc[h, "partial_rank_ic"] * 100.0 if h in sub.index else np.nan for h in h_order]
            ax.plot(range(len(h_order)), vals, marker=mk, lw=2.0, color=col, label=sname)
        ax.axvline(5, color="#dc2626", ls=":", lw=1.4, label="OpenGap (Exec Boundary)")
        ax.axhline(0, color="#111827", lw=0.9, ls="--")
        ax.set_xticks(range(len(h_order))); ax.set_xticklabels(h_order, rotation=40, ha="right", fontsize=7.5)
        ax.set_ylabel("Partial RankIC (Ctrl Real A1+Ind+YM, %)")
        ax.set_title(ttl, fontsize=10.2, fontweight="bold")
        ax.grid(alpha=0.25); ax.legend(fontsize=7.8)
    fig.suptitle("TS-T12-C2: Pre-Pricing, Untradable Open Gap & Post-Execution Drift Paths (-60d to +180d)", fontsize=11.5, fontweight="bold")
    fig.tight_layout()
    fig.savefig(fig_dir / "fig03_t12_event_price_paths.png")
    plt.close(fig)


def _fig04_age_x_horizon_heatmap(fig_dir: Path) -> None:
    p = t12_out_dir("decay_asymmetry") / "t12_c3_age_x_horizon_matrix.csv"
    if not p.exists():
        return
    df = pd.read_csv(p)
    ages = ["0-5td", "6-10td", "11-20td", "21-40td", "41-60td", "61-90td", "91-120td", "121-180td", "181-240td"]
    fwds = [5, 10, 20]
    fig, axes = plt.subplots(1, 3, figsize=(14.5, 4.8), dpi=160)
    for ax, tr, sig, ttl in [
        (axes[0], "MDA", "MDA_NegRiskHeadwind", "MD&A RiskHeadwind\n(Peaks 11-20td, Dies >60td)"),
        (axes[1], "IR", "IR_FwdOutlook", "IR FwdOutlook\n(Fast Decay: Peaks 0-5td)"),
        (axes[2], "IR", "IR_NegEvasiveness", "IR NegEvasiveness\n(Slow Delayed Diffusion)"),
    ]:
        sub = df[(df["track"] == tr) & (df["signal"] == sig)]
        mat = np.full((len(ages), len(fwds)), np.nan)
        for i, ag in enumerate(ages):
            for j, fh in enumerate(fwds):
                m = sub[(sub["age_bucket"] == ag) & (sub["fwd_horizon_td"] == fh)]
                if len(m):
                    mat[i, j] = float(m["partial_rank_ic"].iloc[0]) * 100.0
        im = ax.imshow(mat, cmap="RdYlGn", vmin=-5.0, vmax=8.0, aspect="auto")
        for i in range(len(ages)):
            for j in range(len(fwds)):
                if np.isfinite(mat[i, j]):
                    ax.text(j, i, f"{mat[i, j]:+.2f}%", ha="center", va="center", fontsize=7.8, color="#111827", fontweight="bold" if abs(mat[i, j]) >= 3.0 else "normal")
        ax.set_yticks(range(len(ages))); ax.set_yticklabels(ages, fontsize=8.0)
        ax.set_xticks(range(len(fwds))); ax.set_xticklabels([f"Fwd {f}td" for f in fwds], fontsize=8.5)
        ax.set_title(ttl, fontsize=9.8, fontweight="bold")
    fig.suptitle("TS-T12-C3: 2D Signal Age x Forward Holding Horizon Marginal Partial RankIC Matrix", fontsize=11.5, fontweight="bold")
    fig.subplots_adjust(top=0.84, bottom=0.10, left=0.06, right=0.87, wspace=0.26)
    cbar_ax = fig.add_axes([0.895, 0.12, 0.016, 0.70])
    fig.colorbar(im, cax=cbar_ax, label="Marginal Future Partial RankIC (%)")
    fig.savefig(fig_dir / "fig04_t12_age_x_horizon_heatmap.png")
    plt.close(fig)


def _fig05_pos_neg_decay(fig_dir: Path) -> None:
    p = t12_out_dir("decay_asymmetry") / "t12_c2_event_curves_and_asymmetry.csv"
    if not p.exists():
        return
    df = pd.read_csv(p)
    segs = ["[0,5]", "[5,10]", "[10,20]", "[20,40]", "[40,60]", "[60,90]", "[90,120]", "[120,180]"]
    fig, axes = plt.subplots(1, 2, figsize=(13.5, 4.8), dpi=160)
    for ax, tr, sigs, ttl in [
        (axes[0], "MDA", [("MDA_PosGrowthDriver", C_BLUE, "o", "Positive: New Growth Driver"), ("MDA_NegRiskHeadwind", C_RED, "s", "Negative: New Risk/Headwind"), ("MDA_NegCashflowWarn", C_AMBER, "^", "Negative: Cashflow/Inv Warning")], "A. MD&A Positive vs Negative Marginal Segment IC"),
        (axes[1], "IR", [("IR_DemandOrder", C_BLUE, "o", "Positive: Demand/Order Trend"), ("IR_GuidanceRevision", C_AMBER, "^", "History: Guidance Revision"), ("IR_NegEvasiveness", C_RED, "s", "Negative: Mgmt Evasiveness (Inverted)")], "B. IR Positive vs Negative Marginal Segment IC"),
    ]:
        for sname, col, mk, lbl in sigs:
            sub = df[(df["track"] == tr) & (df["signal"] == sname)].set_index("horizon_label")
            vals = [sub.loc[h, "partial_rank_ic"] * 100.0 if h in sub.index else np.nan for h in segs]
            ax.plot(range(len(segs)), vals, marker=mk, lw=2.1, color=col, label=lbl)
        ax.axhline(0, color="#111827", lw=1.0, ls="--")
        ax.set_xticks(range(len(segs))); ax.set_xticklabels(segs, fontsize=8.5)
        ax.set_xlabel("Post-Disclosure Trading-Day Segment")
        ax.set_ylabel("Segment Marginal Partial RankIC (%)")
        ax.set_title(ttl, fontsize=10.0, fontweight="bold")
        ax.grid(alpha=0.25); ax.legend(fontsize=8.0)
    fig.suptitle("TS-T12-D1: Asymmetric Pricing Speed — Positive Growth vs Negative Risk/Evasiveness Semantics", fontsize=11.5, fontweight="bold")
    fig.tight_layout()
    fig.savefig(fig_dir / "fig05_t12_pos_neg_decay_curves.png")
    plt.close(fig)


def _fig06_quadrants(fig_dir: Path) -> None:
    p = t12_out_dir("decay_asymmetry") / "t12_d2_four_quadrants.csv"
    if not p.exists():
        return
    df = pd.read_csv(p)
    fig, axes = plt.subplots(1, 2, figsize=(13.5, 4.9), dpi=160)
    for ax, sig, ttl in [
        (axes[0], "MDA_NegRiskHeadwind", "A. MD&A RiskHeadwind x Frozen A1 (60d Excess & Tail Loss)"),
        (axes[1], "IR_NegEvasiveness", "B. IR NegEvasiveness x Frozen A1 (60d Excess & Tail Loss)"),
    ]:
        sub = df[df["signal"] == sig].reset_index(drop=True)
        x = np.arange(len(sub))
        ax2 = ax.twinx()
        b1 = ax.bar(x - 0.18, sub["mean_ex_60d"] * 100.0, width=0.35, color=C_BLUE, alpha=0.88, label="Mean 60d Excess Ret (%)")
        b2 = ax2.bar(x + 0.18, sub["tail_loss15_60d"] * 100.0, width=0.35, color=C_RED, alpha=0.72, label="60d Tail Loss (<-15%) Rate (%)")
        ax.axhline(0, color="#111827", lw=0.9)
        ax.set_xticks(x)
        ax.set_xticklabels([f"{r.a1_group}\n{r.text_group}\n(n={r.n})" for r in sub.itertuples()], fontsize=7.6)
        ax.set_ylabel("Mean 60d Excess Return (%)", color=C_BLUE)
        ax2.set_ylabel("Tail Loss (<-15%) Rate (%)", color=C_RED)
        ax.set_title(ttl, fontsize=9.8, fontweight="bold")
        ax.grid(axis="y", alpha=0.2)
        ax.legend(handles=[b1, b2], loc="upper right", fontsize=7.8)
    fig.suptitle("TS-T12-D2: Frozen A1 x Semantic Four-Quadrant Interaction (Long-Only Investable vs Excluded Leg)", fontsize=11.5, fontweight="bold")
    fig.tight_layout()
    fig.savefig(fig_dir / "fig06_t12_a1_x_text_quadrants.png")
    plt.close(fig)


def _fig07_08_transmission(fig_dir: Path) -> None:
    p1 = t12_out_dir("transmission") / "t12_e1_l0_l13_transmission_summary.csv"
    p2 = t12_out_dir("transmission") / "t12_e4_constraint_ablations.csv"
    if p1.exists():
        df = pd.read_csv(p1)
        w_layers = ["L5_Input_Score_Fusion", "L6_Post_EMA_030", "L7_WithinInd_StyleOrth_Overlay", "L8_SoftTilt_RawWeights", "L9_Industry_BoxCap_Proj", "L10_HardBeta_QP", "L11_NoTradeRegion_20pct", "L12_Actual_Executed_Weights"]
        short_w = ["L5\nInput", "L6\nEMA(0.3)", "L7\nStd+Orth", "L8\nSoftTilt", "L9\nIndCap", "L10\nHardBeta", "L11\n20% NTR", "L12\nExecFill"]
        fig, axes = plt.subplots(1, 2, figsize=(13.8, 5.0), dpi=160)
        for strat, col, mk in [
            ("F4b_MDA_365d_PreEMA_vs_P2Std", C_AMBER, "o"),
            ("M4_MDA_60td_PostEMA_vs_P2Raw", C_RED, "s"),
            ("M7_IR_60td_PostEMA_vs_P2Raw", C_BLUE, "^"),
        ]:
            sub = df[df["strategy"] == strat].set_index("layer")
            tcs = [sub.loc[l, "mean_tc_diag_cov"] if l in sub.index else np.nan for l in w_layers]
            axes[0].plot(range(len(w_layers)), tcs, marker=mk, lw=2.2, color=col, label=strat)
            sh_layers = w_layers[3:]
            shifts = [sub.loc[l, "avg_oneway_active_shift_pct"] if l in sub.index else np.nan for l in sh_layers]
            axes[1].plot(range(len(sh_layers)), shifts, marker=mk, lw=2.2, color=col, label=strat)
        axes[0].set_xticks(range(len(w_layers))); axes[0].set_xticklabels(short_w, fontsize=8.0)
        axes[0].set_ylabel("Incremental Risk-Adjusted TC_diag (Covered Stocks)")
        axes[0].set_title("A. L5 -> L12 Incremental Transfer Coefficient Waterfall", fontsize=10.0, fontweight="bold")
        axes[0].grid(alpha=0.25); axes[0].legend(fontsize=7.8)

        axes[1].set_xticks(range(5)); axes[1].set_xticklabels(short_w[3:], fontsize=8.2)
        axes[1].set_ylabel("One-Way Active Weight Shift vs P2 (%)")
        axes[1].set_title("B. L8 -> L12 Active Weight Absorption (Industry/Beta/NTR)", fontsize=10.0, fontweight="bold")
        axes[1].grid(alpha=0.25); axes[1].legend(fontsize=7.8)
        fig.suptitle("TS-T12-E1/E3: Code-Native Layer-by-Layer Alpha Transmission Loss (L5 -> L12)", fontsize=11.5, fontweight="bold")
        fig.tight_layout()
        fig.savefig(fig_dir / "fig07_t12_l0_l13_transmission_loss.png")
        plt.close(fig)

    if p2.exists():
        dfa = pd.read_csv(p2)
        fig, axes = plt.subplots(1, 2, figsize=(13.8, 5.2), dpi=160)
        for ax, mode, ttl in [
            (axes[0], "MDA_365d_PreEMA_w10", "A. MDA 365d Pre-EMA: Marginal Text ΔExcess & TC"),
            (axes[1], "MDA_60td_PostEMA_w12", "B. MDA 60td Post-EMA: Marginal Text ΔExcess & TC"),
        ]:
            sub = dfa[dfa["text_mode"] == mode].reset_index(drop=True)
            y = np.arange(len(sub))
            cols = [C_GREEN if v > 0 else C_RED for v in sub["delta_excess_bps"]]
            ax.barh(y, sub["delta_excess_bps"], color=cols, alpha=0.85)
            ax.axvline(0, color="#111827", lw=1.0)
            ax.set_yticks(y)
            ax.set_yticklabels([f"{r.ablation}\n(TC={r.exec_delta_tc_diag_cov:.2f}, ΔTO={r.delta_to:+.2f}x)" for r in sub.itertuples()], fontsize=7.6)
            ax.set_xlabel("Marginal Text Annualized Excess vs Matched P2 (bps)")
            ax.set_title(ttl, fontsize=9.8, fontweight="bold")
            ax.grid(axis="x", alpha=0.25)
        fig.suptitle("TS-T12-E4: Controlled Constraint Ablations — Isolating EMA, Hysteresis, NTR, Industry, Beta & Costs", fontsize=11.5, fontweight="bold")
        fig.tight_layout()
        fig.savefig(fig_dir / "fig08_t12_transfer_coefficient.png")
        plt.close(fig)


def _fig09_14_fusion_and_2019(fig_dir: Path) -> None:
    f_dir = t12_out_dir("fusion")
    p_led = f_dir / "t12_f_fusion_ledger_2016_2021.csv"
    p_cur = f_dir / "t12_cumulative_excess_curves.csv"
    p_sum = f_dir / "t12_fgh_summary.json"
    p_plq = f_dir / "t12_g3_full_qp_random_placebos.csv"
    p_det = f_dir / "t12_g3_deterministic_placebos.csv"
    p_rob = f_dir / "t12_g4_cost_and_init_robustness.csv"

    if not p_led.exists():
        return
    dfl = pd.read_csv(p_led)
    summary = json.loads(p_sum.read_text(encoding="utf-8")) if p_sum.exists() else {}

    # Fig 09: Cumulative Net Excess Curves
    if p_cur.exists():
        dfc = pd.read_csv(p_cur)
        dt = pd.to_datetime(dfc["date"])
        fig, ax = plt.subplots(figsize=(12.8, 5.2), dpi=160)
        best_nm = summary.get("best_t12_formal_candidate", {}).get("Strategy", "T12_M4_MDA_PostEMA_60td")
        plot_specs = [
            ("C0_F0_B0_Prime_T09", C_SLATE, "--", 1.8, "C0: B0_Prime (Frozen)"),
            ("C1_P2_TitleRules", "#111827", "-", 2.3, "C1: P2 TitleRules (Primary Benchmark)"),
            ("C2_F4b_T11_MDA10_365d", C_AMBER, "-.", 2.0, "C2: T11 F4b (365d Pre-EMA)"),
            (best_nm, C_RED, "-", 2.4, f"Best T12: {best_nm}"),
            ("T12_M4_MDA_PostEMA_60td", "#7c3aed", ":", 1.8, "T12 M4: MDA 60td Post-EMA"),
            ("T12_M3_MDA_RiskHeadwind_SoftPen", C_GREEN, ":", 1.8, "T12 M3: RiskHeadwind SoftPen"),
            ("T12_M7_IR_PostEMA_NegEvas_HN1", C_BLUE, ":", 1.8, "T12 M7: IR PostEMA HN1+NegEvas"),
        ]
        seen = set()
        for col, c, ls, lw, lbl in plot_specs:
            if col in dfc.columns and col not in seen:
                seen.add(col)
                ax.plot(dt, dfc[col] * 100.0, color=c, ls=ls, lw=lw, label=lbl)
        ax.axhline(0, color="#94a3b8", lw=0.8)
        ax.set_ylabel("Cumulative Net Excess Return vs CSI 500 TR (%)")
        ax.set_title("TS-T12-F: Cumulative Net Excess Return Paths of Frozen Controls & Low-DoF Semantic Candidates (2016-2021 DEV)", fontsize=11.0, fontweight="bold")
        ax.grid(alpha=0.25); ax.legend(fontsize=8.2, loc="upper left")
        fig.tight_layout()
        fig.savefig(fig_dir / "fig09_t12_fusion_cum_excess_curves.png")
        plt.close(fig)

    # Fig 10: Placebo Distributions (Full-QP Random + Deterministic PL5-PL10)
    if p_plq.exists() and p_det.exists():
        dfq = pd.read_csv(p_plq)
        dfd = pd.read_csv(p_det)
        fig, axes = plt.subplots(1, 2, figsize=(13.8, 5.0), dpi=160)
        f4b_ir = float(dfl.loc[dfl["Strategy"] == "C2_F4b_T11_MDA10_365d", "IR"].iloc[0])
        p2_ir = float(dfl.loc[dfl["Strategy"] == "C1_P2_TitleRules", "IR"].iloc[0])
        m7_ir = float(dfl.loc[dfl["Strategy"] == "T12_M7_IR_PostEMA_NegEvas_HN1", "IR"].iloc[0])
        for ptype, col in [("F4b_PL1_CS_Perm", C_BLUE), ("F4b_PL4_Persistent_EventLevel", C_AMBER), ("M7_IR_60td_PL1_CS_Perm", C_GREEN)]:
            g = dfq[dfq["placebo_type"] == ptype]["ir"]
            if len(g):
                axes[0].hist(g, bins=7, alpha=0.55, color=col, edgecolor="white", label=ptype)
        axes[0].axvline(p2_ir, color="#111827", ls="--", lw=1.8, label=f"Frozen P2 (IR={p2_ir:.3f})")
        axes[0].axvline(f4b_ir, color=C_RED, lw=2.2, label=f"F4b Real (IR={f4b_ir:.3f})")
        axes[0].axvline(m7_ir, color=C_NAVY, ls="-.", lw=2.2, label=f"M7 IR Real (IR={m7_ir:.3f})")
        axes[0].set_xlabel("2016-2021 WF Information Ratio (IR)"); axes[0].set_ylabel("Seed Count")
        axes[0].set_title("A. Full-QP Random & Persistent Event-Level Placebos", fontsize=9.8, fontweight="bold")
        axes[0].grid(alpha=0.25); axes[0].legend(fontsize=7.3)

        y = np.arange(len(dfd))
        cols = [C_GREEN if v > 0 else C_SLATE for v in dfd["Delta_vs_P2_bps"]]
        axes[1].barh(y, dfd["Delta_vs_P2_bps"], color=cols, alpha=0.88)
        axes[1].axvline(0, color="#111827", lw=1.0)
        axes[1].set_yticks(y); axes[1].set_yticklabels(dfd["Strategy"], fontsize=7.6)
        axes[1].set_xlabel("Annualized Net Excess Delta vs Frozen P2 (bps)")
        axes[1].set_title("B. Deterministic Mechanistic Placebos (PL5-PL10)", fontsize=9.8, fontweight="bold")
        axes[1].grid(axis="x", alpha=0.25)
        fig.suptitle("TS-T12-G3: Comprehensive 10-Type Matched Placebo Verification", fontsize=11.5, fontweight="bold")
        fig.tight_layout()
        fig.savefig(fig_dir / "fig10_t12_placebo_distributions.png")
        plt.close(fig)

    # Fig 11: Yearly Delta & Tail Risk Comparison
    attr_f4b = summary.get("attribution_2019_f4b", {})
    attr_best = summary.get("attribution_2019_best_t12", {})
    yrs = [2016, 2017, 2018, 2019, 2020, 2021]
    fig, axes = plt.subplots(1, 2, figsize=(13.6, 4.9), dpi=160)
    y_f4 = [float(attr_f4b.get("yearly_gross_diff_bps", {}).get(str(y), 0.0)) for y in yrs]
    y_bt = [float(attr_best.get("yearly_gross_diff_bps", {}).get(str(y), 0.0)) for y in yrs]
    x = np.arange(len(yrs))
    axes[0].bar(x - 0.18, y_f4, width=0.35, color=C_AMBER, label="F4b (365d Pre-EMA) - P2")
    axes[0].bar(x + 0.18, y_bt, width=0.35, color=C_RED, label=f"{attr_best.get('strategy', 'Best T12')} - P2")
    axes[0].axhline(0, color="#111827", lw=1.0)
    axes[0].set_xticks(x); axes[0].set_xticklabels([str(y) for y in yrs])
    axes[0].set_ylabel("Yearly Gross Active Contribution vs P2 (bps)")
    axes[0].set_title("A. Year-by-Year Active Return Delta vs Frozen P2", fontsize=10.0, fontweight="bold")
    axes[0].grid(axis="y", alpha=0.25); axes[0].legend(fontsize=8.2)

    sub_f = dfl.copy()
    axes[1].scatter(sub_f["Turnover_1W"], sub_f["IR"], c=[C_RED if f else C_NAVY for f in sub_f["Is_Formal_T12_Cand"]], s=70, alpha=0.9)
    for r in sub_f.itertuples():
        axes[1].annotate(r.Strategy.replace("T12_", "").replace("C0_", "").replace("C1_", "").replace("C2_", ""), (r.Turnover_1W, r.IR), fontsize=6.6, xytext=(3, 2), textcoords="offset points")
    axes[1].set_xlabel("Annualized One-Way Turnover (x)")
    axes[1].set_ylabel("2016-2021 WF Information Ratio (IR)")
    axes[1].set_title("B. Efficiency Frontier: IR vs One-Way Turnover", fontsize=10.0, fontweight="bold")
    axes[1].grid(alpha=0.25)
    fig.suptitle("TS-T12-G2/G4: Yearly Stability & Risk-Turnover Efficiency Comparison", fontsize=11.5, fontweight="bold")
    fig.tight_layout()
    fig.savefig(fig_dir / "fig11_t12_yearly_delta_and_risk.png")
    plt.close(fig)

    # Fig 12: 2019 Negative Attribution Deep-Dive
    if attr_f4b:
        fig, axes = plt.subplots(1, 2, figsize=(13.8, 5.0), dpi=160)
        # Left: Fresh vs Stale & Overweight vs Underweight in 2019
        fr = attr_f4b.get("y2019_by_freshness_bps", {})
        dr = attr_f4b.get("y2019_by_direction_bps", {})
        cats = ["FRESH\n(<=60td)", "STALE\n(>60td)", "UNCOVERED", "OVERWEIGHT\n(dw>0)", "UNDERWEIGHT\n(dw<0)"]
        vals = [fr.get("FRESH_LE60TD", 0.0), fr.get("STALE_GT60TD", 0.0), fr.get("UNCOVERED", 0.0), dr.get("OVERWEIGHT", 0.0), dr.get("UNDERWEIGHT", 0.0)]
        cols = [C_GREEN if v >= 0 else C_RED for v in vals]
        axes[0].bar(range(len(cats)), vals, color=cols, alpha=0.88)
        axes[0].axhline(0, color="#111827", lw=1.0)
        axes[0].set_xticks(range(len(cats))); axes[0].set_xticklabels(cats, fontsize=8.2)
        axes[0].set_ylabel("2019 Gross Contribution vs P2 (bps)")
        axes[0].set_title("A. F4b 2019 Drawdown Decomposition (Freshness & Direction)", fontsize=9.8, fontweight="bold")
        axes[0].grid(axis="y", alpha=0.25)

        # Right: Top-8 Negative & Top-4 Positive Stocks in 2019
        neg_s = attr_f4b.get("y2019_top10_negative_stocks", [])[:8]
        pos_s = attr_f4b.get("y2019_top5_positive_stocks", [])[:4]
        comb = neg_s + pos_s[::-1]
        y = np.arange(len(comb))
        svals = [c["total_contrib_bps"] for c in comb]
        scols = [C_RED if v < 0 else C_GREEN for v in svals]
        axes[1].barh(y, svals, color=scols, alpha=0.88)
        axes[1].axvline(0, color="#111827", lw=1.0)
        axes[1].set_yticks(y)
        axes[1].set_yticklabels([f"{c['security_id']} (dir={c.get('llm_dir_lazy','')}, stale={c.get('pct_stale','')}%)" for c in comb], fontsize=7.6)
        axes[1].set_xlabel("2019 Gross Contribution vs P2 (bps)")
        axes[1].set_title("B. 2019 Top Negative Contributors vs Positive Controls", fontsize=9.8, fontweight="bold")
        axes[1].grid(axis="x", alpha=0.25)
        fig.suptitle("TS-T12-H: 2019 Negative-Contribution Attribution Deep-Dive (F4b - P2)", fontsize=11.5, fontweight="bold")
        fig.tight_layout()
        fig.savefig(fig_dir / "fig12_t12_2019_attribution.png")
        plt.close(fig)

    # Fig 13: Cost Stress & Init/Anchor Robustness
    if p_rob.exists():
        dfr = pd.read_csv(p_rob)
        fig, axes = plt.subplots(1, 2, figsize=(13.5, 4.8), dpi=160)
        cs = dfr[dfr["check"].str.startswith("CostStress_")]
        c_ord = ["CostStress_0.0x_ZeroCost", "CostStress_1.0x_BaseCost", "CostStress_1.5x_StressCost", "CostStress_2.0x_HeavyCost"]
        for snm, col, mk in [("P2", "#111827", "o"), ("F4b", C_AMBER, "s"), (summary.get("best_t12_formal_candidate", {}).get("Strategy", ""), C_RED, "^")]:
            sub = cs[cs["strategy"] == snm].set_index("check")
            if len(sub):
                vals = [sub.loc[c, "ann_excess"] * 100.0 if c in sub.index else np.nan for c in c_ord]
                axes[0].plot(range(len(c_ord)), vals, marker=mk, lw=2.2, color=col, label=snm)
        axes[0].set_xticks(range(len(c_ord))); axes[0].set_xticklabels(["0.0x\nZero", "1.0x\nBase", "1.5x\nStress", "2.0x\nHeavy"])
        axes[0].set_ylabel("Annualized Net Excess Return (%)")
        axes[0].set_title("A. Transaction Cost Stress Test (0x to 2x)", fontsize=10.0, fontweight="bold")
        axes[0].grid(alpha=0.25); axes[0].legend(fontsize=8.0)

        non_cs = dfr[~dfr["check"].str.startswith("CostStress_") & (dfr["strategy"] != "P2")]
        if len(non_cs):
            y = np.arange(len(non_cs))
            axes[1].barh(y, non_cs["delta_vs_p2_bps"], color=[C_GREEN if v > 0 else C_RED for v in non_cs["delta_vs_p2_bps"]], alpha=0.88)
            axes[1].axvline(0, color="#111827", lw=1.0)
            axes[1].set_yticks(y); axes[1].set_yticklabels([f"{r.strategy}\n[{r.check}]" for r in non_cs.itertuples()], fontsize=7.8)
            axes[1].set_xlabel("Annualized Net Excess Delta vs Matched P2 (bps)")
            axes[1].set_title("B. 2013-Init & +1W Anchor Shift Robustness", fontsize=10.0, fontweight="bold")
            axes[1].grid(axis="x", alpha=0.25)
        fig.suptitle("TS-T12-G4: Transaction Cost, Initialization & Rebalance Anchor Robustness", fontsize=11.5, fontweight="bold")
        fig.tight_layout()
        fig.savefig(fig_dir / "fig13_t12_cost_turnover_sensitivity.png")
        plt.close(fig)

    # Fig 14: Final Frozen Candidate Decision Scorecard
    fig, ax = plt.subplots(figsize=(13.0, 5.2), dpi=160)
    sub_all = dfl.sort_values("IR", ascending=True).reset_index(drop=True)
    y = np.arange(len(sub_all))
    cols = []
    for r in sub_all.itertuples():
        if r.Strategy in ("C1_P2_TitleRules", "C3_P2_StdA1_ZeroText"):
            cols.append("#0f172a" if r.Strategy == "C1_P2_TitleRules" else "#475569")
        elif r.Strategy == "C0_F0_B0_Prime_T09":
            cols.append(C_SLATE)
        elif r.Is_Formal_T12_Cand and pd.notna(r.Holm_p_vs_P2_M8) and r.Holm_p_vs_P2_M8 < 0.05 and r.Delta_vs_P2_bps > 0:
            cols.append(C_GREEN)
        elif r.Delta_vs_P2_bps > 0:
            cols.append(C_AMBER)
        else:
            cols.append(C_RED)
    ax.barh(y, sub_all["IR"], color=cols, alpha=0.88)
    p2_ir = float(dfl.loc[dfl["Strategy"] == "C1_P2_TitleRules", "IR"].iloc[0])
    ax.axvline(p2_ir, color="#0f172a", ls="--", lw=1.8, label=f"Frozen P2 Benchmark (IR={p2_ir:.4f})")
    for idx_r, r in enumerate(sub_all.itertuples()):
        hp = f"Holm={r.Holm_p_vs_P2_M8:.3f}" if pd.notna(r.Holm_p_vs_P2_M8) else r.Family
        tx = max(float(r.IR), p2_ir) + 0.010 if r.Strategy != "C0_F0_B0_Prime_T09" else float(r.IR) + 0.010
        ax.text(tx, idx_r, f"ΔP2={r.Delta_vs_P2_bps:+.1f}bp | NWp={r.NW_p_vs_P2:.3f} | {hp}", va="center", fontsize=7.4)
    ax.set_yticks(y); ax.set_yticklabels(sub_all["Strategy"], fontsize=8.0)
    ax.set_xlim(0.9, max(float(sub_all["IR"].max()) + 0.42, 1.85))
    ax.set_xlabel("2016-2021 DEV Walk-Forward Information Ratio (IR)")
    ax.set_title("TS-T12-I: Final Candidate Decision Matrix (Black=P2 Frozen | Green=Pass Holm<0.05 | Amber=Positive Non-Sig | Red=Below P2)", fontsize=10.2, fontweight="bold")
    ax.grid(axis="x", alpha=0.25); ax.legend(loc="lower right", fontsize=8.2)
    fig.tight_layout()
    fig.savefig(fig_dir / "fig14_t12_final_decision_matrix.png")
    plt.close(fig)


def main() -> None:
    fig_dir = t12_out_dir("figures")
    _fig01_architecture(fig_dir)
    _fig02_c0_c5_controls(fig_dir)
    _fig03_event_price_paths(fig_dir)
    _fig04_age_x_horizon_heatmap(fig_dir)
    _fig05_pos_neg_decay(fig_dir)
    _fig06_quadrants(fig_dir)
    _fig07_08_transmission(fig_dir)
    _fig09_14_fusion_and_2019(fig_dir)
    pngs = sorted(fig_dir.glob("*.png"))
    print(f"Generated {len(pngs)} publication figures under {fig_dir}:", flush=True)
    for p in pngs:
        print(f"  {p.name} ({p.stat().st_size/1024:.1f} KB)")


if __name__ == "__main__":
    main()
