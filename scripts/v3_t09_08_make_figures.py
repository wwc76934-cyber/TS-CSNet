"""TS-T09-J3: Generate All 14 Real-Data Research Figures under `outputs/v3_research/t09/figures/`.

Every chart reads strictly from verified real experiment outputs (CSV/JSON/NPZ/Parquet) under
`outputs/v3_research/t09/` and `data/text_t09/`. Zero synthetic/mock numbers!
"""

from __future__ import annotations

import json
from pathlib import Path
import sys
from typing import Any, Dict, List

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as patches
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from tscs_alpha.v2.panel import load_v2_panel
from tscs_alpha.v3.paths import panel_13y_path, t09_data_dir, t09_out_dir

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False
plt.rcParams["figure.dpi"] = 150


def _save(fig, path: Path) -> None:
    fig.tight_layout()
    fig.savefig(path, dpi=160, bbox_inches="tight")
    plt.close(fig)


def fig01_architecture(out_dir: Path) -> None:
    fig, ax = plt.subplots(figsize=(13.5, 6.2))
    ax.set_xlim(0, 14)
    ax.set_ylim(0, 7)
    ax.axis("off")
    ax.set_title("TS-CSNet V3.0 (TS-T09): 重大风险语义理解、PIT历史检索与组合风控研究架构", fontsize=14, fontweight="bold", pad=12)

    boxes = [
        (0.3, 4.4, 2.7, 1.9, "#E3F2FD", "#1565C0", "1. DEV 风险公告平台 (T09-C)\n• 4,256 条 CSI500 DEV 公告\n• 1,653 下载 / 1,494 解析成功\n• 可逆偏移清洗 + C3 流失审计\n• 2022-2025 确认期严格封存"),
        (3.5, 4.4, 3.0, 1.9, "#E8F5E9", "#2E7D32", "2. 严格 PIT 历史检索 (T09-D)\n• 2010-2021 22,305 条历史池\n• R0/R1/R2/R3(BM25)/R4(Emb)/R5\n• 8 状态生命周期 + 10 变化因子\n• 历史发布 < 当前决策 (不变性)"),
        (7.0, 4.4, 3.1, 1.9, "#FFF3E0", "#E65100", "3. 20维 LLM 抽取与评测 (T09-E/F)\n• Qwen3-4B / Qwen2.5-7B / Qwen3-8B\n• 确定性 PIT 财务算子 (市值/净资产)\n• 160 篇分层评测 + 8 项污染审计\n• 消除 first_disclosure 坍缩"),
        (10.6, 4.4, 3.1, 1.9, "#F3E5F5", "#6A1B9A", "4. 双模型长文本向量 (Round-A)\n• Qwen3-Embedding-0.6B + BGE-M3\n• 512-Token 重叠滑窗分块聚合\n• 同样本 Title vs Body vs T+B\n• 0% 静默 2048-Token 截断"),
        (1.0, 1.1, 4.0, 2.1, "#FFEBEE", "#C62828", "5. 多层风险预测竞赛 (T09-G: M0–M9)\n• 主目标: 首次可卖出后20日重挫 ≤ -15%\n• 严格交易日历标签成熟 (label_avail ≤ cut)\n• 强结构化 M0 + 规则/TF-IDF/Emb/LLM/融合\n• 公司聚类 & 时间块 CI + LOYO + Holm + MDE"),
        (5.6, 1.1, 4.0, 2.1, "#E0F7FA", "#00695C", "6. 冻结 B0_Prime 组合风控 (T09-H: P0–P8)\n• 修复 A4 权重恢复漏洞 (100% 严格归零)\n• 6 种风控模式 + 突发风险日频覆盖层\n• 真实 A 股 T+1 / 跌停锁仓 / 停牌 / 成本\n• 双周调仓 vs 风险触发即刻退出对照"),
        (10.1, 1.1, 3.6, 2.1, "#ECEFF1", "#37474F", "7. 安慰剂归因与决策 (T09-H4/J)\n• 11 项严格安慰剂对照 (行业/市值/换手/延迟)\n• 规避损失 vs 再分配 vs Beta/风格归因\n• Q1–Q10 客观裁决枚举 + 18 项回归测试\n• Colab 自主算力严格 ≤ 35 CU"),
    ]
    for x, y, w, h, fc, ec, txt in boxes:
        rect = patches.FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.12", facecolor=fc, edgecolor=ec, linewidth=1.8)
        ax.add_patch(rect)
        ax.text(x + w / 2, y + h / 2, txt, ha="center", va="center", fontsize=8.8, color="#111111", linespacing=1.35)

    arrows = [
        ((3.05, 5.35), (3.45, 5.35)),
        ((6.55, 5.35), (6.95, 5.35)),
        ((10.15, 5.35), (10.55, 5.35)),
        ((5.0, 4.35), (3.2, 3.25)),
        ((8.5, 4.35), (3.6, 3.25)),
        ((12.0, 4.35), (4.2, 3.25)),
        ((5.05, 2.15), (5.55, 2.15)),
        ((9.65, 2.15), (10.05, 2.15)),
    ]
    for p1, p2 in arrows:
        ax.annotate("", xy=p2, xytext=p1, arrowprops=dict(arrowstyle="->", color="#455A64", lw=1.8))

    _save(fig, out_dir / "fig01_t09_risk_intelligence_architecture.png")


def fig02_corpus_attrition(out_dir: Path) -> None:
    df_f = pd.read_csv(t09_out_dir("corpus") / "c3_selection_bias_and_attrition.csv")
    df_g = pd.read_csv(t09_out_dir("corpus") / "c3_attrition_by_group.csv")
    yr_df = df_g[df_g["Group_Type"] == "pub_year"].copy()
    yr_df["Year"] = yr_df["Group_Value"].astype(int)
    yr_df = yr_df.sort_values("Year")

    fig, axes = plt.subplots(1, 3, figsize=(15.5, 4.8))
    # Panel A: Funnel counts
    short_lbl = ["1.全量DEV", "2a.实质风险", "2b.例行非实质", "3.旧T08(282)", "4.T09目标", "5.下载成功", "6.解析成功", "7.首日可卖", "8.WF成熟"]
    vals = df_f["N_Events"].to_numpy()
    cols = ["#546E7A", "#C62828", "#78909C", "#FF8F00", "#1E88E5", "#1976D2", "#2E7D32", "#43A047", "#00695C"]
    axes[0].barh(short_lbl[::-1], vals[::-1], color=cols[::-1])
    for i, v in enumerate(vals[::-1]):
        axes[0].text(v + 45, i, f"{int(v)}", va="center", fontsize=8.5)
    axes[0].set_title("A. 多阶段样本覆盖与流失漏斗", fontsize=10.5, fontweight="bold")
    axes[0].set_xlabel("事件数量")

    # Panel B: Selection bias comparison (All 4256 vs Legacy T08 282 vs T09 1494)
    pick_idx = [0, 3, 6]
    sub_b = df_f.iloc[pick_idx]
    metrics_b = ["HighV2_Share_Pct", "Year2018_Share_Pct", "Locked_Day0_Pct", "Avoidable_Tail15_Rate_Pct"]
    m_labels = ["高V2占比%", "2018年占比%", "首日锁仓%", "可规避重挫%"]
    x = np.arange(len(metrics_b))
    w = 0.25
    for bi, (lbl, clr) in enumerate([("全量DEV(4256)", "#546E7A"), ("旧T08(282)", "#E65100"), ("T09扩展(1494)", "#2E7D32")]):
        row = sub_b.iloc[bi]
        axes[1].bar(x + (bi - 1) * w, [row[m] for m in metrics_b], width=w, label=lbl, color=clr)
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(m_labels, fontsize=8.8)
    axes[1].set_title("B. 样本选择偏差对比（T09大幅纠偏）", fontsize=10.5, fontweight="bold")
    axes[1].legend(fontsize=8)
    axes[1].grid(axis="y", alpha=0.3)

    # Panel C: Yearly PDF coverage T08 vs T09
    axes[2].bar(yr_df["Year"] - 0.18, yr_df["Legacy_T08_Parsed"], width=0.35, label="旧T08解析数", color="#FF8F00")
    axes[2].bar(yr_df["Year"] + 0.18, yr_df["T09_Parse_OK"], width=0.35, label="T09解析成功数", color="#1565C0")
    axes[2].set_title("C. 逐年 DEV 风险 PDF 正文扩展覆盖", fontsize=10.5, fontweight="bold")
    axes[2].set_xlabel("年份")
    axes[2].set_ylabel("解析成功文档数")
    axes[2].legend(fontsize=8.5)
    axes[2].grid(axis="y", alpha=0.3)

    _save(fig, out_dir / "fig02_corpus_coverage_and_attrition.png")


def fig03_lifecycle_cases(out_dir: Path) -> None:
    master = pd.read_parquet(t09_data_dir("corpus") / "dev_risk_enriched_master.parquet")
    mat = master[master["is_material_risk"]].copy()

    fig, axes = plt.subplots(1, 2, figsize=(14.5, 5.2))
    # Panel A: 8-state lifecycle distribution on material risks + mean avoidable_ex_20d
    st_grp = mat.groupby("lifecycle_stage_rule").agg(
        n=("document_id", "size"),
        mean_av20=("avoidable_ex_20d", lambda s: 100.0 * float(s.mean())),
        tail15=("avoidable_ex_20d", lambda s: 100.0 * float((s <= -0.15).mean())),
    ).sort_values("n", ascending=False)
    ax0 = axes[0]
    bars = ax0.bar(st_grp.index, st_grp["n"], color="#1976D2", alpha=0.82)
    ax0.set_title("A. 实质风险公告 8 状态生命周期分布与可规避重挫率", fontsize=10.5, fontweight="bold")
    ax0.set_ylabel("公告条数", color="#1976D2")
    ax0.tick_params(axis="x", rotation=25)
    ax0b = ax0.twinx()
    ax0b.plot(st_grp.index, st_grp["tail15"], color="#C62828", marker="o", lw=2.0, label="可规避20日重挫率(%)")
    ax0b.set_ylabel("可规避20日重挫率 (%)", color="#C62828")
    ax0b.legend(loc="upper right", fontsize=8.5)

    # Panel B: Real multi-event firm lifecycle timeline cases (pick top 3 firms with >= 4 material notices spanning >= 2 stages!)
    firm_stats = mat.groupby("security_id").agg(n=("document_id", "size"), n_st=("lifecycle_stage_rule", "nunique"))
    top_firms = firm_stats[(firm_stats["n"] >= 4) & (firm_stats["n_st"] >= 3)].sort_values("n", ascending=False).head(4).index.tolist()
    if len(top_firms) < 3:
        top_firms = firm_stats.sort_values("n", ascending=False).head(4).index.tolist()

    stage_color = {
        "FIRST_DISCLOSURE": "#1E88E5", "FOLLOW_UP": "#78909C", "ESCALATION": "#D32F2F",
        "MITIGATION": "#2E7D32", "RESOLUTION": "#00897B", "CORRECTION": "#FB8C00", "UNKNOWN": "#9E9E9E",
    }
    ax1 = axes[1]
    for yi, fid in enumerate(top_firms):
        sub_f = mat[mat["security_id"] == fid].sort_values("pub_date").head(8)
        dts = pd.to_datetime(sub_f["pub_date"])
        ax1.plot(dts, [yi] * len(dts), color="#B0BEC5", lw=1.5, zorder=1)
        for dt_v, st_v in zip(dts, sub_f["lifecycle_stage_rule"]):
            ax1.scatter([dt_v], [yi], color=stage_color.get(st_v, "#555"), s=75, zorder=3, edgecolors="white", lw=0.7)
    ax1.set_yticks(range(len(top_firms)))
    ax1.set_yticklabels(top_firms, fontsize=9)
    ax1.set_title("B. 真实上市公司多期风险事件生命周期演化案例 (DEV)", fontsize=10.5, fontweight="bold")
    ax1.set_xlabel("公告发布时间")
    handles = [plt.Line2D([0], [0], marker="o", color="w", markerfacecolor=c, markersize=7, label=k) for k, c in stage_color.items() if k != "UNKNOWN"]
    ax1.legend(handles=handles, fontsize=7.5, ncol=2, loc="best")
    ax1.grid(axis="x", alpha=0.3)

    _save(fig, out_dir / "fig03_event_lifecycle_cases.png")


def fig04_title_vs_body(out_dir: Path) -> None:
    df_g1 = pd.read_csv(t09_out_dir("prediction") / "g1_primary_avoidable_tail15_m0_m9.csv").set_index("Model")
    df_sec = pd.read_csv(t09_out_dir("prediction") / "g2_secondary_targets_m0_m9.csv").set_index("Model")

    families = [
        ("TF-IDF", "M3_Title_TFIDF", "M4_Body_TFIDF", "M4b_TitleBody_TFIDF"),
        ("Qwen3-Emb-0.6B", "M5a_Qwen3_Emb_Title", "M5b_Qwen3_Emb_Body", "M5c_Qwen3_Emb_TitleBody"),
        ("BAAI/bge-m3", "M6a_BGEM3_Title", "M6b_BGEM3_Body", "M6c_BGEM3_TitleBody"),
    ]
    fig, axes = plt.subplots(1, 2, figsize=(13.5, 4.8))
    x = np.arange(len(families))
    w = 0.24

    for ax, tgt_lbl, is_primary in [
        (axes[0], "A. 主目标: 可规避20日重挫 (avoidable_ex_20d ≤ -15%)", True),
        (axes[1], "B. 次目标: 原始20日重挫 (ex_20d ≤ -15%)", False),
    ]:
        for vi, (v_lbl, clr) in enumerate([("仅标题 (Title)", "#78909C"), ("仅正文 (Body)", "#1976D2"), ("标题+正文 (Title+Body)", "#2E7D32")]):
            ys = []
            yerr_lo, yerr_hi = [], []
            for _, m_t, m_b, m_tb in families:
                m_use = [m_t, m_b, m_tb][vi]
                if m_use in df_g1.index:
                    v = float(df_g1.loc[m_use, "ROC_AUC"]) if is_primary else float(df_sec.loc[m_use, "ROC_Ex20_Tail15"])
                    ys.append(v)
                    if is_primary:
                        lo = float(df_g1.loc[m_use, "Firm_CI_Lo"])
                        hi = float(df_g1.loc[m_use, "Firm_CI_Hi"])
                        yerr_lo.append(max(0.0, v - lo))
                        yerr_hi.append(max(0.0, hi - v))
                else:
                    ys.append(np.nan)
                    yerr_lo.append(0.0); yerr_hi.append(0.0)
            bars = ax.bar(x + (vi - 1) * w, ys, width=w, label=v_lbl, color=clr, alpha=0.88)
            if is_primary:
                ax.errorbar(x + (vi - 1) * w, ys, yerr=[yerr_lo, yerr_hi], fmt="none", ecolor="#263238", capsize=3, lw=1.1)
            for b, val in zip(bars, ys):
                if np.isfinite(val):
                    ax.text(b.get_x() + b.get_width() / 2, val + 0.012, f"{val:.3f}", ha="center", va="bottom", fontsize=8)
        ax.axhline(0.50, color="#B71C1C", ls="--", lw=1.0, alpha=0.6)
        ax.set_xticks(x)
        ax.set_xticklabels([f[0] for f in families], fontsize=9.5)
        ax.set_ylim(0.38, 0.80)
        ax.set_ylabel("ROC-AUC (并列安全)")
        ax.set_title(tgt_lbl, fontsize=10.5, fontweight="bold")
        ax.legend(fontsize=8.2)
        ax.grid(axis="y", alpha=0.3)

    _save(fig, out_dir / "fig04_title_vs_body_prediction.png")


def fig05_historical_retrieval_increment(out_dir: Path) -> None:
    df_f2 = pd.read_csv(t09_out_dir("semantic_eval") / "f2_model_and_retrieval_comparison.csv")
    df_g1 = pd.read_csv(t09_out_dir("prediction") / "g1_primary_avoidable_tail15_m0_m9.csv").set_index("Model")

    fig, axes = plt.subplots(1, 2, figsize=(13.8, 4.8))
    # Panel A: Semantic stage understanding (R0 vs R1 vs R5 vs Hybrid) on Qwen3-4B & Qwen2.5-7B
    runs = ["Qwen3_4B_fp16_R0_None", "Qwen3_4B_fp16_R1_Stats", "Qwen3_4B_fp16_R5_Hybrid", "Qwen25_7B_nf4_R0_None", "Qwen25_7B_nf4_R5_Hybrid", "Qwen3_8B_nf4_R5_Hybrid"]
    sub = df_f2[df_f2["run_name"].isin(runs) & (df_f2["status"] == "EVALUATED")].copy()
    if len(sub):
        lbls = [r.replace("_fp16", "").replace("_nf4", "") for r in sub["run_name"]]
        x = np.arange(len(sub))
        w = 0.25
        axes[0].bar(x - w, sub["disclosure_stage_macro_f1_silver"], width=w, label="LLM Stage Macro-F1", color="#1565C0")
        axes[0].bar(x, sub["hybrid_stage_macro_f1_silver"], width=w, label="Rule+LLM Hybrid F1", color="#2E7D32")
        axes[0].bar(x + w, sub["escalation_recall_silver"], width=w, label="升级召回率 (Esc Recall)", color="#E65100")
        axes[0].set_xticks(x)
        axes[0].set_xticklabels(lbls, rotation=22, ha="right", fontsize=8.2)
        axes[0].set_ylim(0, 1.05)
        axes[0].set_title("A. 历史检索对风险阶段与升级理解的语义增量 (160篇评测)", fontsize=10, fontweight="bold")
        axes[0].legend(fontsize=8)
        axes[0].grid(axis="y", alpha=0.3)

    # Panel B: Downstream avoidable tail-risk AUC increment from history (M1->M2, M7->M8)
    pairs_b = [("规则: 仅标题(M1)", "M1_Title_Rules_Logit"), ("规则+PIT历史(M2)", "M2_Title_Hist_Logit")]
    if "M7_LLM_SingleDoc_Logit" in df_g1.index:
        pairs_b.append(("LLM单篇R0(M7)", "M7_LLM_SingleDoc_Logit"))
    if "M8_LLM_HistEnh_Logit" in df_g1.index:
        pairs_b.append(("LLM+历史R5(M8)", "M8_LLM_HistEnh_Logit"))
    if "M8b_LLM_HistEnh_PlusDyn_Logit" in df_g1.index:
        pairs_b.append(("LLM+动态因子(M8b)", "M8b_LLM_HistEnh_PlusDyn_Logit"))
    names_b = [p[0] for p in pairs_b if p[1] in df_g1.index]
    aucs_b = [float(df_g1.loc[p[1], "ROC_AUC"]) for p in pairs_b if p[1] in df_g1.index]
    lo_b = [max(0.0, float(df_g1.loc[p[1], "ROC_AUC"]) - float(df_g1.loc[p[1], "Firm_CI_Lo"])) for p in pairs_b if p[1] in df_g1.index]
    hi_b = [max(0.0, float(df_g1.loc[p[1], "Firm_CI_Hi"]) - float(df_g1.loc[p[1], "ROC_AUC"])) for p in pairs_b if p[1] in df_g1.index]
    clrs = ["#78909C", "#1E88E5", "#FB8C00", "#2E7D32", "#00695C"][: len(names_b)]
    bars = axes[1].bar(names_b, aucs_b, yerr=[lo_b, hi_b], capsize=4, color=clrs, alpha=0.88)
    for b, v in zip(bars, aucs_b):
        axes[1].text(b.get_x() + b.get_width() / 2, v + 0.015, f"{v:.4f}", ha="center", fontsize=8.5)
    axes[1].axhline(0.5, color="#B71C1C", ls="--", lw=1.0, alpha=0.6)
    axes[1].set_ylim(0.38, 0.78)
    axes[1].tick_params(axis="x", rotation=18)
    axes[1].set_ylabel("ROC-AUC (主目标 Avoidable 20d)")
    axes[1].set_title("B. PIT 历史事件增强对下游尾部风险预测的增量", fontsize=10, fontweight="bold")
    axes[1].grid(axis="y", alpha=0.3)

    _save(fig, out_dir / "fig05_historical_retrieval_increment.png")


def fig06_llm_quality_vs_cost(out_dir: Path) -> None:
    df_f2 = pd.read_csv(t09_out_dir("semantic_eval") / "f2_model_and_retrieval_comparison.csv")
    sub = df_f2[df_f2["run_name"].isin(["Qwen3_4B_fp16_R5_Hybrid", "Qwen25_7B_nf4_R5_Hybrid", "Qwen3_8B_nf4_R5_Hybrid"]) & (df_f2["status"] == "EVALUATED")].copy()

    fig, axes = plt.subplots(1, 2, figsize=(13.5, 4.8))
    if len(sub):
        lbls = [r.replace("_R5_Hybrid", "") for r in sub["run_name"]]
        x = np.arange(len(sub))
        w = 0.18
        m_cols = [
            ("schema_valid_rate", "Schema合法率", "#1565C0"),
            ("exact_citation_offset_rate", "精确证据偏移", "#2E7D32"),
            ("event_type_macro_f1_silver", "事件类Macro-F1", "#FB8C00"),
            ("disclosure_stage_macro_f1_silver", "阶段Macro-F1", "#8E24AA"),
        ]
        for mi, (mc, ml, clr) in enumerate(m_cols):
            axes[0].bar(x + (mi - 1.5) * w, sub[mc], width=w, label=ml, color=clr)
        axes[0].set_xticks(x)
        axes[0].set_xticklabels(lbls, fontsize=9.5)
        axes[0].set_ylim(0, 1.08)
        axes[0].set_title("A. 三模型 160 篇 R5 语义抽取质量对比", fontsize=10.5, fontweight="bold")
        axes[0].legend(fontsize=8, ncol=2)
        axes[0].grid(axis="y", alpha=0.3)

        # Panel B: Quality vs Compute Cost (CU / 1,000 docs)
        cu = sub["est_cu_per_1000_docs"].astype(float).to_numpy()
        comp_q = (0.35 * sub["event_type_macro_f1_silver"] + 0.35 * sub["disclosure_stage_macro_f1_silver"] + 0.30 * sub["exact_citation_offset_rate"]).to_numpy()
        clrs_p = ["#1565C0", "#2E7D32", "#C62828"][: len(sub)]
        axes[1].scatter(cu, comp_q, s=180, c=clrs_p, edgecolors="black", zorder=3)
        for xi, yi, lb, vram in zip(cu, comp_q, lbls, sub["peak_vram_gb"]):
            axes[1].annotate(f"{lb}\n({xi:.2f} CU/1k, {vram:.1f}GB)", (xi, yi), xytext=(8, -10), textcoords="offset points", fontsize=8.5)
        axes[1].set_xlabel("实测算力成本 (CU / 1,000 篇文档, T4 @ 1.32 CU/hr)")
        axes[1].set_ylabel("综合语义质量得分 (Event/Stage F1 + 证据定位)")
        axes[1].set_title("B. 模型语义质量 vs 推理成本帕累托权衡", fontsize=10.5, fontweight="bold")
        axes[1].grid(alpha=0.3)

    _save(fig, out_dir / "fig06_llm_quality_vs_cost.png")


def fig07_roc_pr_curves(out_dir: Path) -> None:
    oof = pd.read_parquet(t09_out_dir("prediction") / "t09_g_oof_risk_scores_2016_2021.parquet")
    cid = set(pd.read_csv(t09_out_dir("prediction") / "g1_common_wf_sample_ids.csv")["document_id"].astype(str))
    sub = oof[oof["document_id"].astype(str).isin(cid)].copy()
    y = (sub["avoidable_ex_20d"].to_numpy(dtype=float) <= -0.15).astype(float)

    cands = [
        ("M0 结构化风险", "raw_M0_Structured_Logit", "#37474F"),
        ("M2 标题+PIT历史", "raw_M2_Title_Hist_Logit", "#1976D2"),
        ("M4b 正文TF-IDF", "raw_M4b_TitleBody_TFIDF", "#FB8C00"),
        ("M6c BGE-M3正文", "raw_M6c_BGEM3_TitleBody", "#8E24AA"),
        ("M8 LLM+历史R5", "raw_M8_LLM_HistEnh_Logit", "#D32F2F"),
        ("M9 融合模型", "raw_M9_Full_M0_Rules_Sem_Stack", "#2E7D32"),
    ]
    fig, axes = plt.subplots(1, 2, figsize=(13.5, 5.2))
    pos = float(y.sum())
    neg = float(len(y) - pos)

    for lbl, col, clr in cands:
        if col not in sub.columns or not sub[col].notna().all():
            continue
        s = sub[col].to_numpy(dtype=float)
        order = np.argsort(-s)
        yo = y[order]
        tp = np.cumsum(yo)
        fp = np.cumsum(1.0 - yo)
        tpr = np.concatenate([[0.0], tp / max(pos, 1.0)])
        fpr = np.concatenate([[0.0], fp / max(neg, 1.0)])
        prec = tp / np.maximum(tp + fp, 1.0)
        rec = tp / max(pos, 1.0)
        auc_v = float(np.trapezoid(tpr, fpr))
        pr_v = float(np.sum(np.diff(np.concatenate([[0.0], rec])) * prec))
        axes[0].plot(fpr, tpr, label=f"{lbl} (AUC={auc_v:.3f})", color=clr, lw=2.0)
        axes[1].plot(rec, prec, label=f"{lbl} (PR={pr_v:.3f})", color=clr, lw=2.0)

    axes[0].plot([0, 1], [0, 1], "k--", alpha=0.45, lw=1.0)
    axes[0].set_title("A. 主目标 ROC 曲线 (WF 2016–2021 共同样本)", fontsize=10.5, fontweight="bold")
    axes[0].set_xlabel("False Positive Rate")
    axes[0].set_ylabel("True Positive Rate")
    axes[0].legend(fontsize=8.2, loc="lower right")
    axes[0].grid(alpha=0.3)

    axes[1].axhline(pos / max(len(y), 1), color="k", ls="--", alpha=0.45, lw=1.0, label=f"基准发生率={pos/len(y):.3f}")
    axes[1].set_title("B. 主目标 Precision-Recall 曲线", fontsize=10.5, fontweight="bold")
    axes[1].set_xlabel("Recall")
    axes[1].set_ylabel("Precision")
    axes[1].legend(fontsize=8.2, loc="upper right")
    axes[1].grid(alpha=0.3)

    _save(fig, out_dir / "fig07_roc_and_pr_curves_m0_m9.png")


def fig08_calibration(out_dir: Path) -> None:
    summ = json.loads((t09_out_dir("prediction") / "t09_g_risk_prediction_summary.json").read_text(encoding="utf-8"))
    df_g1 = pd.read_csv(t09_out_dir("prediction") / "g1_primary_avoidable_tail15_m0_m9.csv").set_index("Model")
    cals = summ.get("calibration_curves", {})

    fig, axes = plt.subplots(1, 2, figsize=(13.5, 4.8))
    pick = [
        ("M0_Structured_Logit", "M0 结构化", "#37474F"),
        ("M2_Title_Hist_Logit", "M2 标题+历史", "#1976D2"),
        ("M6c_BGEM3_TitleBody", "M6c BGE-M3", "#8E24AA"),
        ("M8_LLM_HistEnh_Logit", "M8 LLM+历史", "#D32F2F"),
        ("M9_Full_M0_Rules_Sem_Stack", "M9 融合模型", "#2E7D32"),
    ]
    axes[0].plot([0, 0.55], [0, 0.55], "k--", alpha=0.5, label="完美校准")
    for mk, lbl, clr in pick:
        bins = cals.get(mk, [])
        if bins:
            xs = [b["pred_mean"] for b in bins]
            ys = [b["obs_rate"] for b in bins]
            axes[0].plot(xs, ys, marker="o", lw=1.9, label=lbl, color=clr)
    axes[0].set_title("A. OOF 风险概率校准曲线 (Platt 严格折内校准)", fontsize=10.5, fontweight="bold")
    axes[0].set_xlabel("预测尾部重挫概率")
    axes[0].set_ylabel("实际观测重挫发生率")
    axes[0].legend(fontsize=8.2)
    axes[0].grid(alpha=0.3)

    # Panel B: ECE & Brier Skill Score
    m_show = [p[0] for p in pick if p[0] in df_g1.index]
    l_show = [p[1] for p in pick if p[0] in df_g1.index]
    x = np.arange(len(m_show))
    w = 0.35
    axes[1].bar(x - w / 2, [df_g1.loc[m, "ECE"] for m in m_show], width=w, label="ECE (越低越好)", color="#FB8C00")
    axes[1].bar(x + w / 2, [df_g1.loc[m, "Brier_Skill"] for m in m_show], width=w, label="Brier Skill Score (越高越好)", color="#2E7D32")
    axes[1].axhline(0.0, color="k", lw=0.8)
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(l_show, fontsize=9)
    axes[1].set_title("B. 概率校准误差 (ECE) 与 Brier 技巧得分", fontsize=10.5, fontweight="bold")
    axes[1].legend(fontsize=8.5)
    axes[1].grid(axis="y", alpha=0.3)

    _save(fig, out_dir / "fig08_risk_probability_calibration.png")


def fig09_yearly_and_loyo(out_dir: Path) -> None:
    df_ly = pd.read_csv(t09_out_dir("prediction") / "g3_yearly_and_loyo_stability.csv")
    df_cat = pd.read_csv(t09_out_dir("prediction") / "g3_material_vs_routine_subsamples.csv")

    fig, axes = plt.subplots(1, 2, figsize=(14.0, 4.8))
    models_plot = [
        ("M0_Structured_Logit", "M0 结构化", "#37474F"),
        ("M2_Title_Hist_Logit", "M2 标题+历史", "#1976D2"),
        ("M6c_BGEM3_TitleBody", "M6c BGE-M3", "#8E24AA"),
        ("M8_LLM_HistEnh_Logit", "M8 LLM+历史", "#D32F2F"),
        ("M9_Full_M0_Rules_Sem_Stack", "M9 融合", "#2E7D32"),
    ]
    for mk, lbl, clr in models_plot:
        s = df_ly[df_ly["Model"] == mk].sort_values("Year")
        if len(s):
            axes[0].plot(s["Year"], s["LOYO_ROC_AUC"], marker="o", lw=2.0, label=lbl, color=clr)
    axes[0].axhline(0.50, color="k", ls="--", alpha=0.4)
    axes[0].set_title("A. Leave-One-Year-Out (LOYO) 跨年稳健性", fontsize=10.5, fontweight="bold")
    axes[0].set_xlabel("被剔除的测试年份")
    axes[0].set_ylabel("剩余 5 年 ROC-AUC")
    axes[0].legend(fontsize=8.2)
    axes[0].grid(alpha=0.3)

    # Panel B: Material vs Routine subsamples
    m_keys = [p[0] for p in models_plot if p[0] in set(df_cat["Model"])]
    m_lbls = [p[1] for p in models_plot if p[0] in set(df_cat["Model"])]
    x = np.arange(len(m_keys))
    w = 0.35
    mat_v = [float(df_cat[(df_cat["Subset"] == "MATERIAL_RISK_ONLY") & (df_cat["Model"] == m)]["ROC_AUC"].iloc[0]) for m in m_keys]
    rou_v = [float(df_cat[(df_cat["Subset"] == "ROUTINE_NONMATERIAL_ONLY") & (df_cat["Model"] == m)]["ROC_AUC"].iloc[0]) for m in m_keys]
    axes[1].bar(x - w / 2, mat_v, width=w, label="实质重大风险子集", color="#C62828", alpha=0.85)
    axes[1].bar(x + w / 2, rou_v, width=w, label="例行/非实质负样本子集", color="#546E7A", alpha=0.85)
    axes[1].axhline(0.50, color="k", ls="--", alpha=0.4)
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(m_lbls, fontsize=9)
    axes[1].set_ylim(0.35, 0.80)
    axes[1].set_ylabel("ROC-AUC")
    axes[1].set_title("B. 实质重大风险 vs 例行公告子集稳健性", fontsize=10.5, fontweight="bold")
    axes[1].legend(fontsize=8.5)
    axes[1].grid(axis="y", alpha=0.3)

    _save(fig, out_dir / "fig09_yearly_and_loyo_stability.png")


def fig10_ablation_and_placebos(out_dir: Path) -> None:
    df = pd.read_csv(t09_out_dir("portfolio") / "h5_portfolio_risk_and_placebos_wf.csv")
    df = df[df["Variant"] != "P0_B0_Prime_Frozen"].dropna(subset=["Pair_NetDiff_Ann"]).copy()
    df["Diff_bps"] = df["Pair_NetDiff_Ann"] * 1e4
    df["Lo_bps"] = df["Pair_Boot_Lo"] * 1e4
    df["Hi_bps"] = df["Pair_Boot_Hi"] * 1e4

    fig, ax = plt.subplots(figsize=(11.5, 7.8))
    df_s = df.iloc[::-1].reset_index(drop=True)
    clr_map = {"H1_MAIN_LADDER": "#1565C0", "H2_MECHANISM": "#00897B", "H2_DAILY_OVERLAY": "#6A1B9A", "H4_PLACEBO": "#90A4AE"}
    clrs = [clr_map.get(g, "#607D8B") for g in df_s["Group"]]
    y_pos = np.arange(len(df_s))
    ax.barh(y_pos, df_s["Diff_bps"], color=clrs, alpha=0.88)
    xerr_l = np.maximum(0.0, df_s["Diff_bps"] - df_s["Lo_bps"])
    xerr_h = np.maximum(0.0, df_s["Hi_bps"] - df_s["Diff_bps"])
    ax.errorbar(df_s["Diff_bps"], y_pos, xerr=[xerr_l, xerr_h], fmt="none", ecolor="#263238", capsize=2.5, lw=1.0)
    ax.axvline(0.0, color="#B71C1C", ls="--", lw=1.2)
    ax.set_yticks(y_pos)
    ax.set_yticklabels(df_s["Variant"], fontsize=8.5)
    ax.set_xlabel("相对冻结 B0_Prime 的年化算术超额收益差 (bps/yr, 含 95% 块 Bootstrap CI)")
    ax.set_title("TS-T09-H: 组合风控主阶梯 (P1–P8)、日频覆盖层与 11 项安慰剂对照", fontsize=11.5, fontweight="bold")
    handles = [patches.Patch(color=c, label=k) for k, c in clr_map.items()]
    ax.legend(handles=handles, fontsize=8.5, loc="lower right")
    ax.grid(axis="x", alpha=0.3)

    _save(fig, out_dir / "fig10_ablation_and_placebo_suite.png")


def fig11_event_return_paths(out_dir: Path) -> None:
    oof = pd.read_parquet(t09_out_dir("prediction") / "t09_g_oof_risk_scores_2016_2021.parquet")
    panel = load_v2_panel(panel_13y_path())
    c_all = panel.hfq_close
    b_all = panel.bench_h00905
    n_cal = len(b_all)

    wf = oof[(oof["pub_year"] >= 2016) & (oof["pub_year"] <= 2021)].copy()
    score_col = "prob_FullCov_P8_Struct_Sem" if "prob_FullCov_P8_Struct_Sem" in wf.columns else "prob_All_M2_Title_Hist"
    q80 = float(wf[score_col].quantile(0.80))
    groups = [
        ("实质重大风险 (首次/升级)", wf["is_material_risk"] & wf["lifecycle_stage_rule"].isin(["FIRST_DISCLOSURE", "ESCALATION"]), "#D32F2F"),
        ("实质重大风险 (后续进展)", wf["is_material_risk"] & (wf["lifecycle_stage_rule"] == "FOLLOW_UP"), "#FB8C00"),
        ("例行异常波动公告", wf["is_routine_trading"] & (~wf["is_material_risk"]), "#78909C"),
        ("语义融合 Top-20% 高风险预警", wf[score_col] >= q80, "#6A1B9A"),
    ]
    taus = list(range(-10, 41))
    fig, ax = plt.subplots(figsize=(11.5, 5.2))

    for lbl, mask, clr in groups:
        sub = wf[mask]
        mat_p = []
        for r in sub.itertuples(index=False):
            t0 = int(r.t0)
            sid = int(r.sid)
            if t0 - 11 < 0 or t0 + 40 >= n_cal:
                continue
            p_anc = float(c_all[t0 - 1, sid])
            b_anc = float(b_all[t0 - 1])
            if not (np.isfinite(p_anc) and p_anc > 0 and np.isfinite(b_anc) and b_anc > 0):
                continue
            curve = []
            for tau in taus:
                idx = t0 + tau
                pt, bt = float(c_all[idx, sid]), float(b_all[idx])
                if np.isfinite(pt) and pt > 0 and np.isfinite(bt) and bt > 0:
                    curve.append((pt / p_anc - 1.0) - (bt / b_anc - 1.0))
                else:
                    curve.append(np.nan)
            mat_p.append(curve)
        if mat_p:
            arr = np.nanmean(np.asarray(mat_p, dtype=float), axis=0) * 100.0
            ax.plot(taus, arr, label=f"{lbl} (N={len(mat_p)})", color=clr, lw=2.2)

    ax.axvline(0, color="black", ls="--", lw=1.2, label="t=0 首个可交易日")
    ax.axhline(0, color="gray", ls=":", lw=1.0)
    ax.axvspan(-10, 0, color="#ECEFF1", alpha=0.45, label="公告前已定价区间 [-10, 0)")
    ax.set_title("风险事件前后 [-10, +40] 交易日累计超额收益路径 (WF 2016–2021)", fontsize=11.5, fontweight="bold")
    ax.set_xlabel("相对首个可交易日偏移 (交易日)")
    ax.set_ylabel("相对中证 500 累计超额收益 (%)")
    ax.legend(fontsize=8.5, loc="lower left")
    ax.grid(alpha=0.3)

    _save(fig, out_dir / "fig11_risk_event_return_paths.png")


def fig12_and_13_nav_and_drawdown(out_dir: Path) -> None:
    npz = np.load(t09_out_dir("portfolio") / "h5_daily_nav_curves_wf.npz", allow_pickle=True)
    dts = pd.to_datetime(npz["dates"].astype(str))
    bench = npz["bench_nav"].astype(float)
    df_h5 = pd.read_csv(t09_out_dir("portfolio") / "h5_portfolio_risk_and_placebos_wf.csv").set_index("Variant")

    show_keys = [
        ("P0_B0_Prime_Frozen", "P0 冻结 B0_Prime", "#263238", "--"),
        ("P1_Legacy_T08_G5", "P1 旧T08 G5", "#90A4AE", ":"),
        ("P3_Title_Hist_HardExcl", "P3 标题+历史(严格剔除)", "#1565C0", "-"),
        ("P5_Best_Emb_HardExcl", "P5 最优Embedding", "#8E24AA", "-"),
        ("P7_LLM_HistEnh_HardExcl", "P7 LLM+历史R5", "#D32F2F", "-"),
        ("P8_Struct_Plus_Sem_HardExcl", "P8 结构化+语义融合", "#2E7D32", "-"),
        ("H2_P3_DailyOverlay_ProRata", "H2 P3 日频风险覆盖层", "#E65100", "-."),
    ]

    # Fig 12: Cumulative Excess NAV
    fig, ax = plt.subplots(figsize=(12.2, 5.2))
    for k, lbl, clr, ls in show_keys:
        if k in npz:
            ex = npz[k].astype(float) / bench
            ir_txt = f" (IR={df_h5.loc[k, 'IR']:.3f})" if k in df_h5.index else ""
            ax.plot(dts, ex, label=lbl + ir_txt, color=clr, ls=ls, lw=2.0 if k != "P1_Legacy_T08_G5" else 1.5)
    ax.set_title("冻结 B0_Prime 叠加各类风险控制方案的累计相对净值 (WF 2016–2021)", fontsize=11.5, fontweight="bold")
    ax.set_ylabel("相对中证 500 净值 (P0起点=1.0)")
    ax.legend(fontsize=8.5, loc="upper left")
    ax.grid(alpha=0.3)
    _save(fig, out_dir / "fig12_portfolio_risk_nav_curves.png")

    # Fig 13: Relative Drawdown + Active CVaR5% / Downside Vol
    fig, axes = plt.subplots(1, 2, figsize=(14.0, 4.8))
    for k, lbl, clr, ls in show_keys[:6]:
        if k in npz:
            ex = npz[k].astype(float) / bench
            dd = (ex / np.maximum.accumulate(ex) - 1.0) * 100.0
            axes[0].plot(dts, dd, label=lbl, color=clr, ls=ls, lw=1.7)
    axes[0].set_title("A. 相对中证 500 动态回撤曲线 (%)", fontsize=10.5, fontweight="bold")
    axes[0].set_ylabel("相对回撤 (%)")
    axes[0].legend(fontsize=8)
    axes[0].grid(alpha=0.3)

    keys_bar = [k for k, _, _, _ in show_keys if k in df_h5.index]
    lbls_bar = [k.replace("_HardExcl", "").replace("_Frozen", "") for k in keys_bar]
    x = np.arange(len(keys_bar))
    w = 0.35
    axes[1].bar(x - w / 2, -df_h5.loc[keys_bar, "Active_CVaR5"] * 100.0, width=w, label="日度主动 CVaR 5% 损失(%)", color="#C62828")
    axes[1].bar(x + w / 2, -df_h5.loc[keys_bar, "Rel_MaxDD"] * 100.0 / 10.0, width=w, label="相对最大回撤 / 10 (%)", color="#1565C0")
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(lbls_bar, rotation=24, ha="right", fontsize=8)
    axes[1].set_title("B. 组合尾部风险指标对比 (越低越好)", fontsize=10.5, fontweight="bold")
    axes[1].legend(fontsize=8.2)
    axes[1].grid(axis="y", alpha=0.3)
    _save(fig, out_dir / "fig13_relative_drawdown_and_tail_risk.png")


def fig14_attribution(out_dir: Path) -> None:
    df = pd.read_csv(t09_out_dir("portfolio") / "h5_portfolio_risk_and_placebos_wf.csv").set_index("Variant")
    keys = [k for k in ["P1_Legacy_T08_G5", "P2_Title_Rules_HardExcl", "P3_Title_Hist_HardExcl",
                        "P4_Body_Rules_HardExcl", "P5_Best_Emb_HardExcl", "P6_LLM_SingleDoc_HardExcl",
                        "P7_LLM_HistEnh_HardExcl", "P8_Struct_Plus_Sem_HardExcl"] if k in df.index and pd.notna(df.loc[k, "Net_Excess_Ann"])]

    fig, axes = plt.subplots(1, 2, figsize=(14.0, 5.0))
    x = np.arange(len(keys))
    lbls = [k.replace("_HardExcl", "") for k in keys]
    w = 0.20
    axes[0].bar(x - 1.5 * w, df.loc[keys, "Attr_Avoided_Risk_bps"], width=w, label="直接规避风险股毛贡献", color="#2E7D32")
    axes[0].bar(x - 0.5 * w, df.loc[keys, "Attr_Realloc_bps"], width=w, label="剩余持仓再分配毛贡献", color="#1976D2")
    axes[0].bar(x + 0.5 * w, df.loc[keys, "Attr_BetaTiming_bps"], width=w, label="Beta 变化择时贡献", color="#FB8C00")
    axes[0].bar(x + 1.5 * w, df.loc[keys, "Attr_CostDelta_bps"], width=w, label="换手交易成本变化", color="#C62828")
    axes[0].axhline(0.0, color="k", lw=0.9)
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(lbls, rotation=24, ha="right", fontsize=8.2)
    axes[0].set_ylabel("年化超额归因 (bps/yr)")
    axes[0].set_title("A. 相对 B0_Prime 收益增量来源分解", fontsize=10.5, fontweight="bold")
    axes[0].legend(fontsize=8)
    axes[0].grid(axis="y", alpha=0.3)

    # Panel B: Beta & Top-5 stock contribution concentration
    ax1 = axes[1]
    ax1.bar(x - 0.18, df.loc[keys, "Attr_Top5_Stock_Conc_Pct"], width=0.34, label="Top-5 个股贡献占比(%)", color="#6A1B9A", alpha=0.82)
    ax1.set_xticks(x)
    ax1.set_xticklabels(lbls, rotation=24, ha="right", fontsize=8.2)
    ax1.set_ylabel("Top-5 个股绝对贡献集中度 (%)", color="#6A1B9A")
    ax1b = ax1.twinx()
    ax1b.plot(x, df.loc[keys, "Beta"], color="#E65100", marker="s", lw=2.0, label="Ex-Post Beta")
    ax1b.axhline(float(df.loc["P0_B0_Prime_Frozen", "Beta"]), color="#E65100", ls=":", lw=1.2, label="P0 B0_Prime Beta")
    ax1b.set_ylabel("Ex-Post Portfolio Beta", color="#E65100")
    ax1.set_title("B. 组合 Beta 稳定性与个股贡献集中度", fontsize=10.5, fontweight="bold")
    ax1b.legend(loc="upper right", fontsize=8)
    ax1.grid(axis="y", alpha=0.3)

    _save(fig, out_dir / "fig14_return_and_style_attribution.png")


def main() -> None:
    out_dir = t09_out_dir("figures")
    fig01_architecture(out_dir)
    fig02_corpus_attrition(out_dir)
    fig03_lifecycle_cases(out_dir)
    fig04_title_vs_body(out_dir)
    fig05_historical_retrieval_increment(out_dir)
    fig06_llm_quality_vs_cost(out_dir)
    fig07_roc_pr_curves(out_dir)
    fig08_calibration(out_dir)
    fig09_yearly_and_loyo(out_dir)
    fig10_ablation_and_placebos(out_dir)
    fig11_event_return_paths(out_dir)
    fig12_and_13_nav_and_drawdown(out_dir)
    fig14_attribution(out_dir)
    figs = sorted(p.name for p in out_dir.glob("fig*.png"))
    print(f"Generated {len(figs)} real-data TS-T09 figures in {out_dir}:")
    for fn in figs:
        print("  -", fn)


if __name__ == "__main__":
    main()
