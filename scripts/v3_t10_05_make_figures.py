"""Generate Real-Data Publication Figures for TS-T10 Research Reports (`outputs/v3_research/t10/figures/`)."""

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

from tscs_alpha.v3.paths import t10_out_dir

plt.rcParams["font.sans-serif"] = ["DejaVu Sans", "SimHei", "Microsoft YaHei", "Arial"]
plt.rcParams["axes.unicode_minus"] = False


def main() -> None:
    fig_dir = t10_out_dir("figures")

    # Fig 1: T09 Remediation — P2 vs 20-Seed Matched Random Placebos & Structural Placebos
    rem_csv = t10_out_dir("t09_remediation") / "rem2_p2_matched_placebos_20seeds.csv"
    if rem_csv.exists():
        df = pd.read_csv(rem_csv)
        rnd = df[df["Variant"].str.startswith("PL01_")]
        p2 = df[df["Variant"] == "P2_Title_Rules_HardExcl"].iloc[0]
        pl_s = df[df["Variant"].str.startswith("PL02_") | df["Variant"].str.startswith("PL03_") | df["Variant"].str.startswith("PL04_")]

        fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.4), dpi=160)
        for ax, col, title, b0_val in [
            (axes[0], "Net_Excess_Ann", "Annualized Net Excess Return (2016-2021)", 0.05477),
            (axes[1], "IR", "Information Ratio (2016-2021)", 1.1806),
        ]:
            vals = rnd[col].values * (100 if "Excess" in col else 1)
            ax.hist(vals, bins=9, color="#7f9eb2", edgecolor="white", alpha=0.85, label="20-Seed Random Placebo (N=1,142)")
            ax.axvline(b0_val * (100 if "Excess" in col else 1), color="#555555", ls="--", lw=1.8, label="P0 B0_Prime Baseline")
            colors = ["#d97706", "#2563eb", "#7c3aed"]
            for ci, r in enumerate(pl_s.itertuples(index=False)):
                v = getattr(r, col) * (100 if "Excess" in col else 1)
                ax.axvline(v, color=colors[ci % 3], ls=":", lw=1.7, label=r.Variant.replace("PL02_P2_", "PL02 ").replace("PL03_P2_", "PL03 ").replace("PL04_P2_", "PL04 ").replace("_N1136", ""))
            pv = p2[col] * (100 if "Excess" in col else 1)
            ax.axvline(pv, color="#dc2626", lw=2.6, label=f"P2 Title Rules ({pv:.2f}{'%' if 'Excess' in col else ''})")
            ax.set_title(title, fontsize=10.5, fontweight="bold")
            ax.set_ylabel("Seed Count")
            ax.grid(alpha=0.25)
            ax.legend(fontsize=7.5, loc="upper left")
        fig.suptitle("TS-T09 Remediation: P2_Title_Rules_HardExcl vs Exact N=1,142 Matched Placebos (20 Seeds)", fontsize=11.5, fontweight="bold")
        fig.tight_layout()
        fig.savefig(fig_dir / "fig1_t09_remediation_p2_placebos.png")
        plt.close(fig)

    # Fig 2: A-Share Source Coverage & SZSE vs SSE Exchange Asymmetry (2013-2021 DEV)
    cov_csv = t10_out_dir("source_audit") / "b6_yearly_csi500_coverage.csv"
    if cov_csv.exists():
        dfy = pd.read_csv(cov_csv)
        sources = [
            ("S1_CNINFO_IR_RELATION", "S1: IR Activity Records (SZSE Dominant)"),
            ("S2_CNINFO_OPERATING_RCJY", "S2: Operating Events (rcjy)"),
            ("S3_CNINFO_ANNUAL_REPORT_MDA", "S3: Annual Report MD&A"),
            ("S5_CNINFO_EQUITY_INCENTIVE", "S5: Equity Incentive Plans (Open B5)"),
        ]
        fig, axes = plt.subplots(2, 2, figsize=(11.5, 7.2), dpi=160, sharex=True)
        for ax, (sk, title) in zip(axes.flat, sources):
            sub = dfy[dfy["source_key"] == sk].sort_values("year")
            if len(sub) == 0:
                continue
            ax.plot(sub["year"], sub["cov_all_pct"], marker="o", lw=2.2, color="#111827", label="All CSI 500 (%)")
            ax.plot(sub["year"], sub["cov_szse_pct"], marker="s", lw=1.8, ls="--", color="#2563eb", label="SZSE (%)")
            ax.plot(sub["year"], sub["cov_sse_pct"], marker="^", lw=1.8, ls="-.", color="#dc2626", label="SSE (%)")
            ax.set_title(title, fontsize=10, fontweight="bold")
            ax.set_ylabel("Annual Firm Coverage (%)")
            ax.set_ylim(-3, 108)
            ax.grid(alpha=0.25)
            ax.legend(fontsize=8)
        fig.suptitle("TS-T10-B6: Dynamic CSI 500 Annual Coverage & Exchange Asymmetry (2013-2021 DEV)", fontsize=12, fontweight="bold")
        fig.tight_layout()
        fig.savefig(fig_dir / "fig2_source_coverage_exchange_asymmetry.png")
        plt.close(fig)

    # Fig 3: Competing B0-B6 Next-Quarter Fundamental Prediction RankIC (Pilot A / B / C)
    bench_csv = t10_out_dir("pilots") / "t10_e_competing_benchmarks_b0_b6.csv"
    if bench_csv.exists():
        dfb = pd.read_csv(bench_csv)
        sub_f = dfb[(dfb["layer"] == "FUNDAMENTAL_PRIMARY") & (dfb["target"].isin(["f1_sq_rev_yoy", "f1_sq_deduct_np_yoy_scaled"]))]
        if len(sub_f) > 0:
            tracks = ["PILOT_A_IR_SINGLE", "PILOT_B_IR_HISTORY", "PILOT_C_MDA_LAZY_PRICES"]
            fig, axes = plt.subplots(1, 3, figsize=(14.5, 5.2), dpi=160)
            for ax, tr in zip(axes, tracks):
                st = sub_f[(sub_f["track"] == tr) & (sub_f["target"] == "f1_sq_rev_yoy")].dropna(subset=["value"])
                if len(st) == 0:
                    continue
                st = st.sort_values("value", ascending=True)
                y_pos = np.arange(len(st))
                colors = ["#dc2626" if "LLM" in m else ("#2563eb" if "B0_" in m else "#64748b") for m in st["model"]]
                ax.barh(y_pos, st["value"] * 100.0, color=colors, alpha=0.88)
                # Error bars from firm-clustered CI
                lo = (st["value"] - st["ci_lo"]).clip(lower=0) * 100.0
                hi = (st["ci_hi"] - st["value"]).clip(lower=0) * 100.0
                ax.errorbar(st["value"] * 100.0, y_pos, xerr=[lo, hi], fmt="none", ecolor="#111827", elinewidth=1.0, capsize=2.5)
                ax.axvline(0, color="#111827", lw=1.0)
                ax.set_yticks(y_pos)
                ax.set_yticklabels(st["model"], fontsize=7.8)
                ax.set_xlabel("Next-Quarter Revenue YoY RankIC (%)")
                ax.set_title(tr.replace("_", " "), fontsize=9.5, fontweight="bold")
                ax.grid(axis="x", alpha=0.25)
            fig.suptitle("TS-T10-E5: Competing Benchmark B0-B6 on True PIT Next-Quarter Revenue Growth (Firm-Clustered 95% CI)", fontsize=11.5, fontweight="bold")
            fig.tight_layout()
            fig.savefig(fig_dir / "fig3_pilot_b0_b6_fundamental_ic.png")
            plt.close(fig)

    # Fig 4: TS-T10-F Anti-Contamination & Counterfactual Sensitivity Audit
    cont_csv = t10_out_dir("pilots") / "t10_f_contamination_audit.csv"
    if cont_csv.exists():
        dfc = pd.read_csv(cont_csv)
        if len(dfc) > 0:
            fig, ax = plt.subplots(figsize=(9.5, 4.6), dpi=160)
            models = dfc["model_label"].unique()
            tfs = dfc["transform_type"].unique()
            x = np.arange(len(tfs))
            w = 0.8 / max(len(models), 1)
            for mi, mdl in enumerate(models):
                sub = dfc[dfc["model_label"] == mdl].set_index("transform_type").reindex(tfs)
                vals = sub["mean_score_delta"].fillna(0.0).values
                ax.bar(x + (mi - (len(models) - 1) / 2.0) * w, vals, width=w, label=mdl)
            ax.axhline(0.0, color="#111827", lw=1.0)
            ax.set_xticks(x)
            ax.set_xticklabels([t.replace("_", "\n") for t in tfs], fontsize=8.5)
            ax.set_ylabel("Mean Forward Outlook Score Shift (ΔScore)")
            ax.set_title("TS-T10-F: Contamination Anonymization Stability (T1-T2 ≈ 0) vs Counterfactual Sensitivity (T3-T4 < 0)", fontsize=10.5, fontweight="bold")
            ax.grid(axis="y", alpha=0.25)
            ax.legend(fontsize=8.5)
            fig.tight_layout()
            fig.savefig(fig_dir / "fig4_contamination_counterfactual_audit.png")
            plt.close(fig)

    print(f"Saved TS-T10 figures under {fig_dir}", flush=True)


if __name__ == "__main__":
    main()
