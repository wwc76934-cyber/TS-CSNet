"""Step V2-09: Generate 5 Publication-Grade Research Figures under outputs/v2_research/figures/."""

from __future__ import annotations

import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
import numpy as np
import pandas as pd

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False
plt.rcParams["figure.dpi"] = 180


def main() -> None:
    res_dir = PROJECT_ROOT / "outputs" / "v2_research"
    fig_dir = res_dir / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)

    t03_fac_dir = res_dir / "t03_factors"
    t03_ab_dir = res_dir / "t03_ablation"
    t04_dir = res_dir / "t04_portfolio"
    t05_dir = res_dir / "t05_validation"

    cand_meta = json.loads((t04_dir / "v2_candidate_frozen_config.json").read_text(encoding="utf-8"))
    cand_name = str(cand_meta["v2_candidate_name"])

    # --- Figure 1: 13y Lineage Cumulative NAV & Relative Excess Curve ---
    nav_df = pd.read_csv(t05_dir / "t05_daily_nav_13y.csv")
    nav_df["dt"] = pd.to_datetime(nav_df["date"])
    lin_df = pd.read_csv(t05_dir / "t05_lineage_comparison.csv")
    full_lin = lin_df[lin_df["Subperiod"] == "Full_13y_2013_2025"].set_index("Strategy")
    p0_r = full_lin.loc["B_Extended_P0_OrigSoftTilt"]
    v2_key = [k for k in full_lin.index if k.startswith("V2_Candidate")][0]
    v2_r = full_lin.loc[v2_key]

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(11.5, 7.6), sharex=True, gridspec_kw={"height_ratios": [1.1, 1.0]})
    ax1.plot(nav_df["dt"], nav_df["B0_H00905_NAV"], color="#64748B", lw=1.4, label="B0 CSI 500 TR (H00905)")
    ax1.plot(nav_df["dt"], nav_df["P0_OrigSoftTilt_NAV"], color="#2563EB", lw=1.6, label=f"B-Extended P0 (Ann={p0_r['Ann_Return']:.2%}, Beta={p0_r['ExPost_Beta']:.3f})")
    ax1.plot(nav_df["dt"], nav_df["V2_Candidate_NAV"], color="#D97706", lw=1.8, label=f"{cand_name} (Ann={v2_r['Ann_Return']:.2%}, Beta={v2_r['ExPost_Beta']:.3f})")
    ax1.axvspan(pd.Timestamp("2022-01-01"), nav_df["dt"].max(), color="#FEF3C7", alpha=0.35, label="CONFIRM (2022-2025)")
    ax1.set_ylabel("Cumulative NAV (Start=1.0)")
    ax1.set_title("TS-CSNet 13-Year Audited Backtest (2013-01 to 2025-12): NAV & Excess Curves vs H00905", fontsize=12, fontweight="bold")
    ax1.grid(alpha=0.25)
    ax1.legend(loc="upper left", fontsize=8.5, ncol=2)

    ax2.plot(nav_df["dt"], nav_df["P0_Excess_NAV"], color="#2563EB", lw=1.6, label=f"P0 / B0 (Ex={p0_r['Ann_Excess']:+.2%}, IR={p0_r['IR']:.3f}, RelDD={p0_r['Rel_MaxDD']:.2%})")
    ax2.plot(nav_df["dt"], nav_df["V2_Excess_NAV"], color="#D97706", lw=1.8, label=f"{cand_name} / B0 (Ex={v2_r['Ann_Excess']:+.2%}, IR={v2_r['IR']:.3f}, RelDD={v2_r['Rel_MaxDD']:.2%})")
    ax2.axhline(1.0, color="#94A3B8", ls="--", lw=1.0)
    ax2.axvspan(pd.Timestamp("2022-01-01"), nav_df["dt"].max(), color="#FEF3C7", alpha=0.35)
    ax2.set_ylabel("Relative Excess NAV")
    ax2.set_xlabel("Date (DEV: 2013-2021 | CONFIRM: 2022-2025 | Net of A-share Fees)")
    ax2.grid(alpha=0.25)
    ax2.legend(loc="upper left", fontsize=8.5)
    ax2.xaxis.set_major_locator(mdates.YearLocator())
    ax2.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
    plt.tight_layout()
    fig.savefig(fig_dir / "fig01_13y_lineage_nav_excess.png")
    plt.close(fig)

    # --- Figure 2: Yearly Geometric Excess & Ex-Post Beta (2013-2025) ---
    yr_df = pd.read_csv(t05_dir / "t05_yearly_comparison.csv")
    y_p0 = yr_df[yr_df["Strategy"] == "B_Extended_P0_OrigSoftTilt"].sort_values("Year")
    y_v2 = yr_df[yr_df["Strategy"] == v2_key].sort_values("Year")
    years = y_p0["Year"].to_numpy()
    x = np.arange(len(years))
    w = 0.36

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(11.5, 7.2), sharex=True)
    ax1.bar(x - w / 2, y_p0["Excess_Ret"] * 100.0, width=w, color="#2563EB", alpha=0.85, label="B-Extended P0")
    ax1.bar(x + w / 2, y_v2["Excess_Ret"] * 100.0, width=w, color="#D97706", alpha=0.90, label=cand_name)
    ax1.axhline(0.0, color="#475569", lw=1.0)
    ax1.set_ylabel("Yearly Geometric Excess (%)")
    ax1.set_title("Annual Excess Return & Realized Portfolio Beta (2013-2025, vs CSI 500 TR)", fontsize=12, fontweight="bold")
    ax1.grid(axis="y", alpha=0.25)
    ax1.legend(loc="upper right", fontsize=9)

    ax2.plot(x, y_p0["ExPost_Beta"], marker="o", color="#2563EB", lw=1.8, label="B-Extended P0 Ex-Post Beta")
    ax2.plot(x, y_v2["ExPost_Beta"], marker="s", color="#D97706", lw=1.8, label=f"{cand_name} Ex-Post Beta")
    ax2.axhspan(0.92, 1.08, color="#10B981", alpha=0.12, label="Target Beta Band [0.92, 1.08]")
    ax2.axhline(1.0, color="#64748B", ls="--", lw=1.0)
    ax2.set_ylabel("Realized Daily Beta")
    ax2.set_xticks(x)
    ax2.set_xticklabels([str(int(y)) for y in years])
    ax2.set_xlabel("Calendar Year (Out-of-Sample Rolling Test)")
    ax2.grid(alpha=0.25)
    ax2.legend(loc="lower left", fontsize=8.5)
    plt.tight_layout()
    fig.savefig(fig_dir / "fig02_yearly_excess_and_beta.png")
    plt.close(fig)

    # --- Figure 3: Factor Neutralization ICIR & Feature Ablation F0-F6 ---
    neu_df = pd.read_csv(t03_fac_dir / "single_factor_neutralized.csv")
    neu_full = neu_df[neu_df["Split"] == "Full_13y"]
    raw_icir = neu_full[neu_full["Neutralization"] == "Raw"].set_index("Factor")["RankICIR_Ann"]
    is_icir = neu_full[neu_full["Neutralization"] == "Ind_Size_Neutral"].set_index("Factor")["RankICIR_Ann"]
    fac_order = is_icir.sort_values(ascending=True).index.tolist()

    ab_df = pd.read_csv(t03_ab_dir / "ablation_f0_f6_summary.csv")
    ab_dev = ab_df[ab_df["Subperiod"] == "DEV_9y_2013_2021"].copy()

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.2, 6.2))
    yf = np.arange(len(fac_order))
    ax1.barh(yf - 0.18, [raw_icir[f] for f in fac_order], height=0.35, color="#94A3B8", label="Raw RankICIR")
    ax1.barh(yf + 0.18, [is_icir[f] for f in fac_order], height=0.35, color="#0D9488", label="Ind+Size Neutral ICIR")
    ax1.set_yticks(yf)
    ax1.set_yticklabels(fac_order, fontsize=8.5)
    ax1.set_xlabel("Annualized RankICIR (2013-2025, 332 Periods)")
    ax1.set_title("Single-Factor Raw vs Neutralized ICIR", fontsize=11, fontweight="bold")
    ax1.grid(axis="x", alpha=0.25)
    ax1.legend(loc="lower right", fontsize=8.5)

    xa = np.arange(len(ab_dev))
    ax2.bar(xa - 0.18, ab_dev["RankIC"] * 100.0, width=0.35, color="#2563EB", label="DEV RankIC (%)")
    ax2_t = ax2.twinx()
    ax2_t.plot(xa + 0.18, ab_dev["IR"], color="#D97706", marker="D", lw=1.8, label="DEV Portfolio IR")
    ax2.set_xticks(xa)
    ax2.set_xticklabels(ab_dev["Variant"], rotation=25, ha="right", fontsize=8.5)
    ax2.set_ylabel("DEV Mean RankIC (%)")
    ax2_t.set_ylabel("DEV Portfolio IR")
    ax2.set_title("TS-T03 Feature-Group Ablation F0-F6 (DEV 2013-2021)", fontsize=11, fontweight="bold")
    ax2.grid(axis="y", alpha=0.25)
    h1, l1 = ax2.get_legend_handles_labels()
    h2, l2 = ax2_t.get_legend_handles_labels()
    ax2.legend(h1 + h2, l1 + l2, loc="upper right", fontsize=8.5)
    plt.tight_layout()
    fig.savefig(fig_dir / "fig03_factor_ic_and_ablation.png")
    plt.close(fig)

    # --- Figure 4: TS-T04 Portfolio Progressive Ablation & Risk-Return Tradeoff ---
    t04_df = pd.read_csv(t04_dir / "t04_portfolio_experiments.csv")
    key_vars = [
        "P0_OrigSoftTilt", "P1_BaseFloatMVCap2", "P2_IndStd_SoftTilt",
        "P3b_IndCap2pct", "P4b_Beta092_108", "P5_Ind2pct_Beta092_108",
        "P5b_IndStd_Ind2_Beta092_108", "P6_QP_lam3.0_kap0.03", "P6_QP_lam6.0_kap0.03",
    ]
    if cand_name not in key_vars:
        key_vars.append(cand_name)
    sub_dev = t04_df[(t04_df["Subperiod"] == "DEV_9y_2013_2021") & (t04_df["Variant"].isin(key_vars))].drop_duplicates("Variant")
    sub_conf = t04_df[(t04_df["Subperiod"] == "CONFIRM_4y_2022_2025") & (t04_df["Variant"].isin(key_vars))].drop_duplicates("Variant")
    sub_full = t04_df[(t04_df["Subperiod"] == "Full_13y_2013_2025") & (t04_df["Variant"].isin(key_vars))].drop_duplicates("Variant")

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.5, 5.8))
    xk = np.arange(len(sub_dev))
    dev_map = sub_dev.set_index("Variant")
    conf_map = sub_conf.set_index("Variant")
    ax1.bar(xk - 0.18, [dev_map.loc[v, "IR"] for v in key_vars if v in dev_map.index], width=0.35, color="#2563EB", label="DEV (2013-2021) IR")
    ax1.bar(xk + 0.18, [conf_map.loc[v, "IR"] for v in key_vars if v in conf_map.index], width=0.35, color="#10B981", label="CONFIRM (2022-2025) IR")
    ax1.set_xticks(xk)
    ax1.set_xticklabels([v for v in key_vars if v in dev_map.index], rotation=28, ha="right", fontsize=8)
    ax1.set_ylabel("Portfolio Information Ratio (IR)")
    ax1.set_title("TS-T04 Controlled Portfolio Ablation: DEV vs CONFIRM IR", fontsize=11, fontweight="bold")
    ax1.grid(axis="y", alpha=0.25)
    ax1.legend(fontsize=8.5)

    ax2.scatter(sub_full["ExPost_Beta"], sub_full["IR"], s=np.maximum(40, (1.0 + sub_full["Rel_MaxDD"]) * 120), c=sub_full["Avg_Max_Ind_Dev"] * 100.0, cmap="viridis_r", edgecolor="black", alpha=0.88)
    offsets = {
        "P0_OrigSoftTilt": (-6, -12),
        "P4b_Beta092_108": (6, -9),
        "P5_Ind2pct_Beta092_108": (6, 6),
        "P1_BaseFloatMVCap2": (5, 3),
    }
    for _, r in sub_full.iterrows():
        v_s = str(r["Variant"])
        dx, dy = offsets.get(v_s, (5, 4))
        ax2.annotate(v_s, (r["ExPost_Beta"], r["IR"]), fontsize=7.5, xytext=(dx, dy), textcoords="offset points")
    ax2.axvspan(0.92, 1.08, color="#10B981", alpha=0.10, label="Target Beta [0.92, 1.08]")
    ax2.set_xlabel("Full 13y Ex-Post Beta (vs H00905)")
    ax2.set_ylabel("Full 13y Portfolio IR")
    ax2.set_title("Risk-Return Frontier (Color = Avg Max Ind Dev %)", fontsize=11, fontweight="bold")
    ax2.grid(alpha=0.25)
    ax2.legend(loc="lower right", fontsize=8.5)
    plt.tight_layout()
    fig.savefig(fig_dir / "fig04_portfolio_progression_tradeoff.png")
    plt.close(fig)

    # --- Figure 5: Brinson Attribution, Market Regimes & Cost Stress ---
    br_df = pd.read_csv(t05_dir / "t05_brinson_summary.csv")
    reg_df = pd.read_csv(t05_dir / "t05_regimes.csv")
    cost_df = pd.read_csv(t05_dir / "t05_cost_stress.csv")

    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(14.5, 4.8))
    # Panel 1: Brinson
    xb = np.arange(3)
    b0 = br_df[br_df["Variant"] == "P0_OrigSoftTilt"].iloc[0]
    b2 = br_df[br_df["Variant"] != "P0_OrigSoftTilt"].iloc[0]
    ax1.bar(xb - 0.18, [b0["Ann_Allocation_Pct"] * 100, b0["Ann_Selection_Pct"] * 100, b0["Ann_Interaction_Pct"] * 100], width=0.35, color="#2563EB", label="P0")
    ax1.bar(xb + 0.18, [b2["Ann_Allocation_Pct"] * 100, b2["Ann_Selection_Pct"] * 100, b2["Ann_Interaction_Pct"] * 100], width=0.35, color="#D97706", label=cand_name)
    ax1.axhline(0.0, color="#475569", lw=0.8)
    ax1.set_xticks(xb)
    ax1.set_xticklabels(["Allocation", "Within-Ind Sel.", "Interaction"], fontsize=8.5)
    ax1.set_ylabel("Annualized Gross Active (% vs Proxy)")
    ax1.set_title("Brinson Attribution (13y)", fontsize=10.5, fontweight="bold")
    ax1.grid(axis="y", alpha=0.25)
    ax1.legend(fontsize=8)

    # Panel 2: Regimes
    reg_order = reg_df["Regime"].drop_duplicates().tolist()
    xr = np.arange(len(reg_order))
    rp0 = reg_df[reg_df["Variant"] == "P0_OrigSoftTilt"].set_index("Regime")
    rv2 = reg_df[reg_df["Variant"] == "V2_Candidate"].set_index("Regime")
    ax2.bar(xr - 0.18, [rp0.loc[rg, "IR"] for rg in reg_order], width=0.35, color="#2563EB", label="P0")
    ax2.bar(xr + 0.18, [rv2.loc[rg, "IR"] for rg in reg_order], width=0.35, color="#D97706", label=cand_name)
    ax2.axhline(0.0, color="#475569", lw=0.8)
    ax2.set_xticks(xr)
    ax2.set_xticklabels([rg.split(" ")[0] for rg in reg_order], rotation=20, fontsize=8.5)
    ax2.set_ylabel("Regime IR (Ex-Ante Split)")
    ax2.set_title("Ex-Ante Market Regimes IR", fontsize=10.5, fontweight="bold")
    ax2.grid(axis="y", alpha=0.25)
    ax2.legend(fontsize=8)

    # Panel 3: Cost Stress
    c_order = ["0bp_Gross", "Legacy_10_20to15bp", "Flat_10bp", "Flat_20bp", "Flat_30bp", "Flat_50bp"]
    xc = np.arange(len(c_order))
    cp0 = cost_df[cost_df["Variant"] == "P0_OrigSoftTilt"].set_index("Cost_Scenario")
    cv2 = cost_df[cost_df["Variant"] == "V2_Candidate"].set_index("Cost_Scenario")
    ax3.plot(xc, [cp0.loc[c, "Ann_Excess"] * 100 for c in c_order], marker="o", color="#2563EB", lw=1.7, label="P0 Excess %")
    ax3.plot(xc, [cv2.loc[c, "Ann_Excess"] * 100 for c in c_order], marker="s", color="#D97706", lw=1.7, label=f"{cand_name} Excess %")
    ax3.axhline(0.0, color="#475569", lw=0.8)
    ax3.set_xticks(xc)
    ax3.set_xticklabels(["0bp", "Leg.", "10bp", "20bp", "30bp", "50bp"], fontsize=8.5)
    ax3.set_ylabel("Annualized Net Geometric Excess (%)")
    ax3.set_title("Transaction Cost Stress Test", fontsize=10.5, fontweight="bold")
    ax3.grid(alpha=0.25)
    ax3.legend(fontsize=8)

    plt.tight_layout()
    fig.savefig(fig_dir / "fig05_brinson_regime_cost_stress.png")
    plt.close(fig)
    print(f"Saved 5 research figures to {fig_dir}")


if __name__ == "__main__":
    main()
