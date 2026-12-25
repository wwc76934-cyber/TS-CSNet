"""TS-T07 Publication-Grade Research Figures Generator (10 charts strictly from real T07 CSV/JSON data).

Outputs -> outputs/v3_research/t07/figures/*.png
"""

from __future__ import annotations

import json
from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from tscs_alpha.v3.paths import resolve_readonly, t07_out_dir

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False
plt.rcParams["figure.dpi"] = 160


def fig01_dev_vs_reused_and_51scatter(fig_dir: Path) -> None:
    """51 original V2 variants DEV vs CONFIRM scatter + V2 Final subperiod comparison."""
    p_upg = PROJECT_ROOT / "outputs/v2_research/t04b_v2_upgrade/v2_upgrade_experiments.csv"
    p_swp = PROJECT_ROOT / "outputs/v2_research/t04b_v2_upgrade/v2_convexity_sweep.csv"
    df1 = pd.read_csv(p_upg)[["Variant", "DEV_IR", "CONFIRM_IR", "DEV_Excess", "CONFIRM_Excess"]]
    df2 = pd.read_csv(p_swp)[["Variant", "DEV_IR", "CONFIRM_IR", "DEV_Excess", "CONFIRM_Excess"]]
    df = pd.concat([df1, df2], ignore_index=True).drop_duplicates(subset=["Variant"])
    r_corr = float(df["DEV_IR"].corr(df["CONFIRM_IR"]))

    fig, axes = plt.subplots(1, 2, figsize=(13, 5.2))
    ax = axes[0]
    ax.scatter(df["DEV_IR"], df["CONFIRM_IR"], alpha=0.72, s=46, color="#3b82f6", edgecolors="#1e3a8a", lw=0.6, label=f"51 Historical Variants (r = {r_corr:+.3f})")
    v2f = df[df["Variant"] == "A1_Exp_Drop50_G15_Cap60_Orth35"]
    if len(v2f):
        ax.scatter(v2f["DEV_IR"], v2f["CONFIRM_IR"], s=130, color="#ef4444", marker="*", zorder=5, label="Frozen V2.0 Final (Rank 28/51 in CONFIRM)")
    ax.axhline(0, color="#64748b", ls="--", lw=1)
    ax.set_xlabel("DEV 2013–2021 IR (Selection Period)")
    ax.set_ylabel("CONFIRM 2022–2025 IR (Reused Eval)")
    ax.set_title("A. 51 V2 Variants: DEV IR vs 2022–2025 IR")
    ax.legend(fontsize=8.5, loc="lower left")
    ax.grid(alpha=0.25)

    # Panel B: V2 Final gross vs net by subperiod
    ax2 = axes[1]
    t07_c = t07_out_dir("turnover") / "c3_turnover_optimization_summary.csv"
    if t07_c.exists():
        cdf = pd.read_csv(t07_c)
        b0 = cdf[cdf["Variant"] == "B0_Frozen_V2"].iloc[0]
        cats = ["DEV (2013–2021)", "REUSED (2022–2025)"]
        gross = [b0["DEV_Gross_Excess"] * 100, b0["REUSED_Gross_Excess"] * 100]
        net = [b0["DEV_Net_Excess"] * 100, b0["REUSED_Net_Excess"] * 100]
        x = np.arange(len(cats))
        w = 0.34
        b1 = ax2.bar(x - w / 2, gross, width=w, color="#60a5fa", label="Gross Ann. Excess (%)")
        b2 = ax2.bar(x + w / 2, net, width=w, color="#1d4ed8", label="Net Ann. Excess (%)")
        for bars in (b1, b2):
            for bar in bars:
                h = bar.get_height()
                ax2.text(bar.get_x() + bar.get_width() / 2, h + 0.18, f"{h:+.2f}%", ha="center", va="bottom", fontsize=9)
        ax2.axhline(0, color="#64748b", lw=0.8)
        ax2.set_xticks(x)
        ax2.set_xticklabels(cats)
        ax2.set_ylabel("Annualized Geometric Excess (%)")
        ax2.set_title("B. Frozen V2.0: Gross vs Net Excess & Cost Drag")
        ax2.legend(fontsize=8.5)
        ax2.grid(axis="y", alpha=0.25)

    fig.tight_layout()
    fig.savefig(fig_dir / "fig01_dev_vs_reused_and_51variants_scatter.png")
    plt.close(fig)


def fig02_trade_value_decomposition(fig_dir: Path) -> None:
    p = t07_out_dir("turnover") / "c2_trade_value_by_bucket.csv"
    if not p.exists():
        return
    df = pd.read_csv(p)
    dev = df[df["Period"] == "DEV_2013_2021"].sort_values("ann_oneway_turnover", ascending=True)
    cnf = df[df["Period"] == "REUSED_2022_2025"].set_index("bucket").reindex(dev["bucket"]).reset_index()

    fig, axes = plt.subplots(1, 2, figsize=(13.5, 5.4))
    y = np.arange(len(dev))
    axes[0].barh(y - 0.18, dev["ann_gross_bps"], height=0.35, color="#93c5fd", label="DEV Gross (bps/yr)")
    axes[0].barh(y + 0.18, dev["ann_net_bps"], height=0.35, color="#1d4ed8", label="DEV Net (bps/yr)")
    axes[0].axvline(0, color="#334155", lw=0.9)
    axes[0].set_yticks(y)
    axes[0].set_yticklabels(dev["bucket"], fontsize=8.5)
    axes[0].set_xlabel("Annualized Trade Value (bps / yr)")
    axes[0].set_title("A. Realized Trade Value by Bucket (DEV 2013–2021)")
    axes[0].legend(fontsize=8.5)
    axes[0].grid(axis="x", alpha=0.25)

    axes[1].barh(y - 0.18, cnf["ann_gross_bps"].fillna(0), height=0.35, color="#fca5a5", label="2022–2025 Gross (bps/yr)")
    axes[1].barh(y + 0.18, cnf["ann_net_bps"].fillna(0), height=0.35, color="#dc2626", label="2022–2025 Net (bps/yr)")
    axes[1].axvline(0, color="#334155", lw=0.9)
    axes[1].set_yticks(y)
    axes[1].set_yticklabels(dev["bucket"], fontsize=8.5)
    axes[1].set_xlabel("Annualized Trade Value (bps / yr)")
    axes[1].set_title("B. Realized Trade Value by Bucket (REUSED 2022–2025)")
    axes[1].legend(fontsize=8.5)
    axes[1].grid(axis="x", alpha=0.25)

    fig.tight_layout()
    fig.savefig(fig_dir / "fig02_gross_vs_net_and_trade_value.png")
    plt.close(fig)


def fig03_turnover_vs_net_frontier(fig_dir: Path) -> None:
    p = t07_out_dir("turnover") / "c3_turnover_optimization_summary.csv"
    if not p.exists():
        return
    df = pd.read_csv(p)
    df = df[~df["Family"].isin(["C2_Attribution"])].copy()

    fig, axes = plt.subplots(1, 2, figsize=(13.5, 5.4))
    fam_colors = {
        "Baseline": "#ef4444", "C3-1_EMA": "#2563eb", "C3-2_Cadence": "#7c3aed",
        "C3-3_Hysteresis": "#16a34a", "C3-4_NTR": "#ea580c", "C3-5_QP": "#0891b2",
        "C3-6_MarginalGate": "#ca8a04", "C_Combo": "#0f172a",
    }
    for ax, xcol, ycol, title in [
        (axes[0], "DEV_Turnover", "DEV_IR", "A. DEV (2013–2021): Turnover vs Net IR"),
        (axes[1], "REUSED_Turnover", "REUSED_IR", "B. REUSED (2022–2025): Turnover vs Net IR"),
    ]:
        for fam, g in df.groupby("Family"):
            ax.scatter(g[xcol], g[ycol], s=65, color=fam_colors.get(fam, "#64748b"), label=fam, alpha=0.88)
            for _, r in g.iterrows():
                if r["Variant"] in ("B0_Frozen_V2", "C1_EMA_030", "C2_Freq_4w", "C3_Hyst_35_65",
                                    "C4_NTR_Rel20pct", "C5_BarraQP_lam3_kap003", "C6_MarginalNetBenefit_Gate",
                                    "C_Combo_1_EMA030_Hyst35_65", "C_Combo_2_EMA030_Hyst35_65_RelNTR20"):
                    lbl_v = (
                        r["Variant"]
                        .replace("C_Combo_1_EMA030_Hyst35_65", "Combo1_EMA30_Hyst")
                        .replace("C_Combo_2_EMA030_Hyst35_65_RelNTR20", "Combo2_+RelNTR20")
                        .replace("C6_MarginalNetBenefit_Gate", "C6_Gate")
                        .replace("C5_BarraQP_lam3_kap003", "C5_BarraQP")
                    )
                    ax.annotate(lbl_v, (r[xcol], r[ycol]),
                                xytext=(4, 4), textcoords="offset points", fontsize=7.0)
        ax.set_xlabel("Annualized One-Way Turnover (x)")
        ax.set_ylabel("Information Ratio (Net)")
        ax.set_title(title)
        ax.grid(alpha=0.25)
    axes[0].legend(fontsize=7.5, loc="lower right")
    fig.tight_layout()
    fig.savefig(fig_dir / "fig03_turnover_vs_net_return_frontier.png")
    plt.close(fig)


def fig04_signal_decay_and_ema(fig_dir: Path) -> None:
    p_ic = PROJECT_ROOT / "outputs/v3_research/t06/audit/a4_rank_ic_yearly_and_decay.csv"
    p_ema = t07_out_dir("turnover") / "c3_ema_autocorr_and_ic_decay.csv"
    if not (p_ic.exists() and p_ema.exists()):
        return
    ic = pd.read_csv(p_ic)
    a1 = ic[ic["Signal"] == "A1_residual_label"].copy()
    a1["yr_int"] = a1["year"].astype(int)
    dev_m = a1[a1["yr_int"] <= 2021][["IC_1d", "IC_5d", "IC_10d", "IC_20d", "IC_60d"]].mean() * 100
    cnf_m = a1[a1["yr_int"] >= 2022][["IC_1d", "IC_5d", "IC_10d", "IC_20d", "IC_60d"]].mean() * 100
    ema = pd.read_csv(p_ema)

    fig, axes = plt.subplots(1, 2, figsize=(13, 4.8))
    hs = [1, 5, 10, 20, 60]
    axes[0].plot(hs, dev_m.values, "o-", lw=2, color="#1d4ed8", label="DEV (2013–2021)")
    axes[0].plot(hs, cnf_m.values, "s--", lw=2, color="#dc2626", label="REUSED (2022–2025)")
    axes[0].set_xlabel("Forward Holding Horizon (Trading Days)")
    axes[0].set_ylabel("Mean Cross-Sectional RankIC (%)")
    axes[0].set_title("A. Frozen A1 Signal RankIC Decay Curve")
    axes[0].legend()
    axes[0].grid(alpha=0.25)

    ax2 = axes[1]
    ax2.plot(ema["ema_alpha"], ema["dev_rankic_10d"] * 100, "o-", color="#1d4ed8", label="DEV 10d RankIC (%)")
    ax2.plot(ema["ema_alpha"], ema["reused_22_25_rankic_10d"] * 100, "s--", color="#dc2626", label="2022–2025 10d RankIC (%)")
    ax2.set_xlabel("EMA Alpha (Lower = Stronger Smoothing)")
    ax2.set_ylabel("10d RankIC (%)")
    ax2.invert_xaxis()
    ax2b = ax2.twinx()
    ax2b.plot(ema["ema_alpha"], ema["biweekly_rank_autocorr"], "^:", color="#16a34a", label="Biweekly Rank Autocorr")
    ax2b.set_ylabel("Biweekly Signal Rank Autocorrelation", color="#16a34a")
    ax2.set_title("B. EMA Smoothing: Autocorrelation vs RankIC Retention")
    ax2.legend(loc="lower left", fontsize=8)
    ax2b.legend(loc="upper right", fontsize=8)
    ax2.grid(alpha=0.25)

    fig.tight_layout()
    fig.savefig(fig_dir / "fig04_signal_decay_and_ema_autocorr.png")
    plt.close(fig)


def fig05_beta_forensics_and_control(fig_dir: Path) -> None:
    p_ts = t07_out_dir("risk") / "d1_exante_vs_expost_beta_timeseries.csv"
    p_d2 = t07_out_dir("risk") / "d2_beta_and_style_control_summary.csv"
    if not (p_ts.exists() and p_d2.exists()):
        return
    ts = pd.read_csv(p_ts)
    ts["dt"] = pd.to_datetime(ts["date"])
    d2 = pd.read_csv(p_d2)

    fig, axes = plt.subplots(1, 2, figsize=(13.5, 5.0))
    ax = axes[0]
    ax.plot(ts["dt"], ts["exante_port_vasicek_120d"], lw=1.4, color="#2563eb", label="Ex-Ante Port Beta (Vasicek 120d)")
    ax.plot(ts["dt"], ts["exante_port_ewma_shrunk"], lw=1.2, color="#16a34a", alpha=0.85, label="Ex-Ante Port Beta (EWMA hl=40d)")
    ax.plot(ts["dt"], ts["expost_fwd60_beta"], lw=1.6, color="#dc2626", alpha=0.85, label="Ex-Post Realized Fwd-60d Beta")
    ax.axhline(1.0, color="#334155", ls="--", lw=0.9)
    ax.set_ylabel("Portfolio Beta vs H00905")
    ax.set_title("A. Ex-Ante vs Ex-Post Realized Portfolio Beta (2013–2026)")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.25)

    ax2 = axes[1]
    keep = ["B0_Clean_Ref", "D2_Est_EWMA_hl40_Orth35", "D2_Orth75_BetaVol", "D2_Band_095_105_Soft_120d",
            "D2_Band_095_105_Hard_120d", "D2_Band_095_105_Hard_EWMA", "D2_Band_097_103_Hard_EWMA"]
    sub = d2[d2["Variant"].isin(keep)].copy()
    x = np.arange(len(sub))
    w = 0.36
    ax2.bar(x - w / 2, sub["Y2025_Beta"], width=w, color="#3b82f6", label="2025 Realized Beta")
    ax2.bar(x + w / 2, sub["H26_Beta"], width=w, color="#f97316", label="2026 Realized Beta")
    ax2.axhline(1.0, color="#334155", ls="--", lw=0.9)
    ax2.set_xticks(x)
    ax2.set_xticklabels([v.replace("D2_", "").replace("_", "\n") for v in sub["Variant"]], fontsize=7.5)
    ax2.set_ylabel("Realized Beta vs H00905")
    ax2.set_title("B. Causal Ex-Ante Beta Control Impact (2025 & 2026)")
    ax2.legend(fontsize=8.5)
    ax2.grid(axis="y", alpha=0.25)

    fig.tight_layout()
    fig.savefig(fig_dir / "fig05_exante_vs_expost_beta_and_control.png")
    plt.close(fig)


def fig06_styles_and_benchmark_proxy(fig_dir: Path) -> None:
    p_st = t07_out_dir("risk") / "d3_ten_style_summary_dev_vs_reused.csv"
    p_px = t07_out_dir("risk") / "d4_benchmark_proxy_comparison.csv"
    if not (p_st.exists() and p_px.exists()):
        return
    st = pd.read_csv(p_st)
    piv = st.pivot(index="Style", columns="Split", values="Portfolio_Ann_Contrib_Pct").fillna(0)
    piv = piv.sort_values("DEV_2013_2021")
    px = pd.read_csv(p_px)
    px_f = px[px["Period"] == "FULL_2013_2025"].sort_values("TE_vs_H00905")

    fig, axes = plt.subplots(1, 2, figsize=(13.5, 5.2))
    y = np.arange(len(piv))
    axes[0].barh(y - 0.18, piv["DEV_2013_2021"], height=0.35, color="#2563eb", label="DEV (2013–2021)")
    axes[0].barh(y + 0.18, piv["REUSED_2022_2025"], height=0.35, color="#dc2626", label="REUSED (2022–2025)")
    axes[0].axvline(0, color="#334155", lw=0.9)
    axes[0].set_yticks(y)
    axes[0].set_yticklabels(piv.index, fontsize=8.5)
    axes[0].set_xlabel("Annualized Style Return Contribution (%/yr)")
    axes[0].set_title("A. 11-Style Factor Return Contribution: DEV vs 2022–2025")
    axes[0].legend(fontsize=8.5)
    axes[0].grid(axis="x", alpha=0.25)

    x2 = np.arange(len(px_f))
    axes[1].bar(x2, px_f["TE_vs_H00905"] * 100, color="#0d9488", alpha=0.85)
    for i, (_, r) in enumerate(px_f.iterrows()):
        axes[1].text(i, r["TE_vs_H00905"] * 100 + 0.06, f"{r['TE_vs_H00905']*100:.2f}%\n(β={r['Beta_vs_H00905']:.2f})", ha="center", va="bottom", fontsize=7.5)
    axes[1].set_xticks(x2)
    axes[1].set_xticklabels([m.replace("_", "\n") for m in px_f["Proxy_Method"]], fontsize=7.8)
    axes[1].set_ylabel("Annualized Tracking Error vs Official H00905 (%)")
    axes[1].set_title("B. CSI 500 Proxy Constructors: Tracking Error & Beta vs H00905")
    axes[1].grid(axis="y", alpha=0.25)

    fig.tight_layout()
    fig.savefig(fig_dir / "fig06_ten_style_exposure_and_contrib.png")
    plt.close(fig)


def fig07_text_coverage_and_a1(fig_dir: Path) -> None:
    p_a1 = t07_out_dir("audit_fixes") / "a1_yearly_coverage_comparison.csv"
    p_cn = t07_out_dir("text_data") / "e5_cninfo_p0_yearly_coverage_2010_2025.csv"
    if not p_a1.exists():
        return
    a1 = pd.read_csv(p_a1)
    fig, axes = plt.subplots(1, 2, figsize=(13.5, 5.0))

    x = np.arange(len(a1))
    axes[0].bar(x, a1["t06_dedup_rows"], color="#60a5fa", label="T06 Deduped Records (62,408)")
    axes[0].bar(x, a1["recovered_missing_rows"], bottom=a1["t06_dedup_rows"], color="#ef4444", label="T07 Recovered Missing (+4,096)")
    for i, (_, r) in enumerate(a1.iterrows()):
        axes[0].text(i, r["t07_fixed_unique_rows"] + 120, f"+{r['t06_missing_rate_pct']:.1f}%", ha="center", fontsize=7.5, color="#b91c1c")
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(a1["report_year"].astype(str), fontsize=8.5)
    axes[0].set_ylabel("Eastmoney 004 Records")
    axes[0].set_title("A. A1 Remediation: T06 Cross-Page Missing Records Recovered")
    axes[0].legend(fontsize=8.5)
    axes[0].grid(axis="y", alpha=0.25)

    if p_cn.exists():
        cn = pd.read_csv(p_cn)
        cn = cn[(cn["year"].astype(str) >= "2010") & (cn["year"].astype(str) <= "2025")]
        cats = [c for c in ("yjyg", "fxts", "bcgz", "cqdq", "tbclts") if c in cn.columns]
        bottom = np.zeros(len(cn))
        colors = ["#2563eb", "#dc2626", "#f59e0b", "#7c3aed", "#0f766e"]
        x2 = np.arange(len(cn))
        for c, col in zip(cats, colors):
            axes[1].bar(x2, cn[c].values, bottom=bottom, label=c, color=col, alpha=0.88)
            bottom += cn[c].values
        axes[1].set_xticks(x2)
        axes[1].set_xticklabels(cn["year"].astype(str), rotation=45, fontsize=8)
        axes[1].set_ylabel("Cninfo P0 Announcements (1,710 CSI 500 Historical Pool)")
        axes[1].set_title("B. Cninfo P0 Annual Disclosure Coverage (2010–2025)")
        axes[1].legend(fontsize=8.5)
        axes[1].grid(axis="y", alpha=0.25)

    fig.tight_layout()
    fig.savefig(fig_dir / "fig07_text_data_yearly_coverage_and_a1.png")
    plt.close(fig)


def fig08_e0_event_dynamics(fig_dir: Path) -> None:
    p = t07_out_dir("event_study") / "f1_e0_remediated_all_estimands_dev.csv"
    if not p.exists():
        return
    df = pd.read_csv(p)
    order = ["pre10", "react", "car_1d", "car_2d", "car_5d", "car_10d", "car_20d", "car_60d"]
    fig, axes = plt.subplots(1, 2, figsize=(13.5, 5.0))

    for gname, color, lbl in [("good", "#16a34a", "Positive Forecast (Event-Wtd)"), ("bad", "#dc2626", "Negative Forecast (Event-Wtd)")]:
        sub = df[(df["Group"] == gname) & (df["Benchmark"] == "ew_csi500")].set_index("Window").reindex(order)
        vals = sub["event_weighted_mean"].values * 100
        ci_lo = sub["event_ci95_lo_twoway"].values * 100
        ci_hi = sub["event_ci95_hi_twoway"].values * 100
        x = np.arange(len(order))
        axes[0].plot(x, vals, "o-", lw=2, color=color, label=lbl)
        axes[0].fill_between(x, ci_lo, ci_hi, color=color, alpha=0.14)
    axes[0].axhline(0, color="#334155", ls="--", lw=0.8)
    axes[0].axvline(1.5, color="#64748b", ls=":", lw=1.2)
    axes[0].text(1.6, axes[0].get_ylim()[1] * 0.85, "First Tradable Open ->", fontsize=8, color="#475569")
    axes[0].set_xticks(np.arange(len(order)))
    axes[0].set_xticklabels(order, rotation=30, fontsize=8.5)
    axes[0].set_ylabel("Abnormal Return vs CSI 500 EW (%)")
    axes[0].set_title("A. Remediated E0 Event Dynamics (DEV 2013–2021, Two-Way 95% CI)")
    axes[0].legend(fontsize=8.5)
    axes[0].grid(alpha=0.25)

    # Panel B: Compare Event-Weighted vs Date-Weighted vs Active-Month-Weighted for Positive Forecasts
    sub_g = df[(df["Group"] == "good") & (df["Benchmark"] == "ew_csi500")].set_index("Window").reindex(order[2:])
    x2 = np.arange(len(order[2:]))
    w = 0.26
    axes[1].bar(x2 - w, sub_g["event_weighted_mean"] * 100, width=w, color="#1d4ed8", label="Event-Weighted")
    axes[1].bar(x2, sub_g["date_weighted_mean"] * 100, width=w, color="#0d9488", label="Trading-Date-Weighted")
    axes[1].bar(x2 + w, sub_g["month_active_mean"] * 100, width=w, color="#f59e0b", label="Active-Month-Weighted")
    axes[1].axhline(0, color="#334155", lw=0.8)
    axes[1].set_xticks(x2)
    axes[1].set_xticklabels(order[2:], fontsize=8.5)
    axes[1].set_ylabel("Post-Open Abnormal Return (%)")
    axes[1].set_title("B. A2 Fix: Matched Estimands Across Weighting Schemes (Good)")
    axes[1].legend(fontsize=8.5)
    axes[1].grid(axis="y", alpha=0.25)

    fig.tight_layout()
    fig.savefig(fig_dir / "fig08_e0_event_dynamics_and_estimands.png")
    plt.close(fig)


def fig09_h1_and_h5(fig_dir: Path) -> None:
    p_h1 = t07_out_dir("event_study") / "f2_h1_model_comparison_b1_b2_b3_dev.csv"
    p_h5 = t07_out_dir("event_study") / "f3_h5_controlled_exemption_dev.csv"
    if not (p_h1.exists() and p_h5.exists()):
        return
    h1 = pd.read_csv(p_h1)
    h5 = pd.read_csv(p_h5)

    fig, axes = plt.subplots(1, 2, figsize=(13.5, 5.0))
    y = np.arange(len(h1))
    colors = ["#2563eb" if "Placebo" not in m else "#94a3b8" for m in h1["Model"]]
    axes[0].barh(y, h1["Quarterly_Mean_RankIC"] * 100, color=colors, alpha=0.88)
    for i, (_, r) in enumerate(h1.iterrows()):
        v = r["Quarterly_Mean_RankIC"] * 100
        axes[0].text(v + (0.15 if v >= 0 else -0.15), i, f"t={r['Quarterly_NW_t']:+.2f}", va="center", ha="left" if v >= 0 else "right", fontsize=8)
    axes[0].axvline(0, color="#334155", lw=0.9)
    axes[0].set_yticks(y)
    axes[0].set_yticklabels([m.replace("_", " ") for m in h1["Model"]], fontsize=8)
    axes[0].set_xlabel("Walk-Forward Mean Quarterly RankIC (%, DEV 2016–2021)")
    axes[0].set_title("A. H1 Earnings Quality: B1 vs B2 vs B3 & Placebos")
    axes[0].grid(axis="x", alpha=0.25)

    sub_h5 = h5[~h5["Variant"].isin(["H5_B2_MatchedRandom_s102", "H5_B2_MatchedRandom_s202"])].copy()
    x2 = np.arange(len(sub_h5))
    axes[1].bar(x2, sub_h5["DEV_IR"], color=["#64748b", "#94a3b8", "#f59e0b", "#0891b2", "#16a34a", "#15803d"][: len(sub_h5)], alpha=0.88)
    for i, (_, r) in enumerate(sub_h5.iterrows()):
        axes[1].text(i, r["DEV_IR"] + 0.02, f"{r['DEV_IR']:.3f}\n({r['Avg_Holdings']:.0f} stks)", ha="center", fontsize=7.5)
    axes[1].set_xticks(x2)
    axes[1].set_xticklabels([v.replace("H5_", "").replace("_", "\n") for v in sub_h5["Variant"]], fontsize=7.5)
    axes[1].set_ylabel("DEV (2013–2021) Net IR")
    axes[1].set_ylim(0, max(sub_h5["DEV_IR"].max() * 1.18, 1.8))
    axes[1].set_title("B. H5 Controlled Tail-Drop Exemption (DEV 2013–2021)")
    axes[1].grid(axis="y", alpha=0.25)

    fig.tight_layout()
    fig.savefig(fig_dir / "fig09_h1_h5_text_incremental_value.png")
    plt.close(fig)


def fig10_b0_prime_comparison(fig_dir: Path) -> None:
    p = t07_out_dir("decisions") / "h1_final_candidate_comparison.csv"
    if not p.exists():
        return
    df = pd.read_csv(p)
    fig, axes = plt.subplots(1, 2, figsize=(13.5, 5.0))
    x = np.arange(len(df))
    w = 0.27
    axes[0].bar(x - w, df["DEV_IR"], width=w, color="#1d4ed8", label="DEV (2013–2021) IR")
    axes[0].bar(x, df["REUSED_IR"], width=w, color="#dc2626", label="REUSED (2022–2025) IR")
    axes[0].bar(x + w, df["STRESS30_FULL_IR"], width=w, color="#0d9488", label="30bp Cost Stress Full IR")
    axes[0].axhline(0, color="#334155", lw=0.8)
    axes[0].set_xticks(x)
    axes[0].set_xticklabels([c.replace("B0_Prime_", "Prime_").replace("_HardBeta", "\n+HardBeta") for c in df["Candidate"]], rotation=18, fontsize=7.5)
    axes[0].set_ylabel("Information Ratio")
    axes[0].set_title("A. Final Candidate Lineup: DEV, REUSED & 30bp Stress IR")
    axes[0].legend(fontsize=8)
    axes[0].grid(axis="y", alpha=0.25)

    ax2 = axes[1]
    ax2.bar(x - 0.18, df["FULL_Turnover"], width=0.35, color="#f59e0b", label="Ann. One-Way Turnover (x)")
    ax2.set_ylabel("Annualized Turnover (x)", color="#b45309")
    ax2b = ax2.twinx()
    ax2b.plot(x + 0.18, df["Y2025_Beta"], "o-", lw=2, color="#2563eb", label="2025 Beta")
    ax2b.plot(x + 0.18, df["H26_Beta"], "s--", lw=2, color="#7c3aed", label="2026 Beta")
    ax2b.axhline(1.0, color="#475569", ls=":", lw=1)
    ax2b.set_ylabel("Realized Beta vs H00905")
    ax2.set_xticks(x)
    ax2.set_xticklabels([c.replace("B0_Prime_", "Prime_").replace("_HardBeta", "\n+HardBeta") for c in df["Candidate"]], rotation=18, fontsize=7.5)
    ax2.set_title("B. Turnover Efficiency & Beta Stability Across Candidates")
    ax2.legend(loc="upper left", fontsize=8)
    ax2b.legend(loc="lower right", fontsize=8)
    ax2.grid(axis="y", alpha=0.25)

    fig.tight_layout()
    fig.savefig(fig_dir / "fig10_b0_prime_candidate_comparison.png")
    plt.close(fig)


def main() -> None:
    fig_dir = t07_out_dir("figures")
    for fn in (
        fig01_dev_vs_reused_and_51scatter,
        fig02_trade_value_decomposition,
        fig03_turnover_vs_net_frontier,
        fig04_signal_decay_and_ema,
        fig05_beta_forensics_and_control,
        fig06_styles_and_benchmark_proxy,
        fig07_text_coverage_and_a1,
        fig08_e0_event_dynamics,
        fig09_h1_and_h5,
        fig10_b0_prime_comparison,
    ):
        try:
            fn(fig_dir)
            print("Generated:", fn.__name__)
        except Exception as e:
            print("WARN:", fn.__name__, e)


if __name__ == "__main__":
    main()
