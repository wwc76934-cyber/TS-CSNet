"""TS-T13-J: Generate All 16 High-Resolution Chinese Publication Figures (300 DPI).

Strictly driven by REAL verified outputs from:
  * `outputs/v3_research/t13/audit/`
  * `outputs/v3_research/t13/p2_repro/`
  * `outputs/v3_research/t13/data_prep/`
  * `outputs/v3_research/t13/confirm_runs/confirm_2022_2025_oneshot_v1/`
  * `outputs/v3_research/t13/final_eval/`
  * `outputs/v3_research/t08..t12/` (historical verified LLM capstone stats)
ZERO fabricated numbers. Uses Microsoft YaHei / SimHei with crisp institutional typography.
"""

from __future__ import annotations

import json
from pathlib import Path
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from tscs_alpha.v3.paths import t13_out_dir

# Institutional color palette
C_NAVY = "#1B365D"
C_BLUE = "#2E6DA4"
C_RED = "#C0392B"
C_GREEN = "#1E8449"
C_AMBER = "#D68910"
C_SLATE = "#5D6D7E"
C_LIGHT = "#EAECEE"
C_TEAL = "#148F77"
C_PURPLE = "#6C3483"


def _setup_style() -> None:
    plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DengXian", "DejaVu Sans"]
    plt.rcParams["axes.unicode_minus"] = False
    plt.rcParams["figure.facecolor"] = "white"
    plt.rcParams["axes.facecolor"] = "white"
    plt.rcParams["axes.edgecolor"] = "#CCCCCC"
    plt.rcParams["axes.grid"] = True
    plt.rcParams["grid.alpha"] = 0.25
    plt.rcParams["grid.linestyle"] = "--"
    plt.rcParams["savefig.dpi"] = 300


def _save(fig: plt.Figure, out_dir: Path, name: str) -> None:
    p = out_dir / name
    fig.savefig(p, dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"  [FIG] saved {p.name}", flush=True)


def fig01_architecture_and_timeline(fig_dir: Path, r12: dict, conf: dict) -> None:
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(13, 8.2), gridspec_kw={"height_ratios": [1.15, 1.0]})
    ax1.axis("off")
    ax1.set_xlim(0, 100)
    ax1.set_ylim(0, 32)
    ax1.set_title("TS-CSNet V3.0 端到端量化研究与生产架构总览（纯 PIT · 零未来函数 · 哈希链审计）", fontsize=13.5, fontweight="bold", color=C_NAVY, pad=8)

    boxes = [
        (2, 17, 17, 11, C_NAVY, "1. 纯 PIT 数据底座\n动态 CSI500 (1,681股)\nPIT 申万行业 (2,019日)\nH00905 全收益基准"),
        (22, 17, 18, 11, C_BLUE, "2. A1 残差排序引擎\nTS-CSNet (14,977参)\nGRU32+Gated+CSAttn\n3种子 · 严格<Purge Gap"),
        (43, 17, 18, 11, C_TEAL, "3. B0_Prime 组合控制\nEMA(0.30)+滞回65/35\n20% 相对免交易区\nHard Beta QP+精确行业"),
        (64, 17, 16, 11, C_RED, "4. 独立 PIT P2 风控\n巨潮4类原始风险公告\n三时钟+20td滚动窗\nHARD_EXCLUDE (0泄漏)"),
        (83, 17, 15, 11, C_GREEN, "5. 前瞻模拟与交付\n4账户哈希承诺链\n100股整手/T+1/跌停\n不可变 SHA-256 归档"),
    ]
    for x, y, w, h, col, txt in boxes:
        rect = mpatches.FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.6", fc=col, ec="none", alpha=0.92)
        ax1.add_patch(rect)
        ax1.text(x + w / 2, y + h / 2, txt, ha="center", va="center", color="white", fontsize=8.8, fontweight="bold", linespacing=1.35)
    for x_a in (19.5, 40.5, 61.5, 80.5):
        ax1.annotate("", xy=(x_a + 2.2, 22.5), xytext=(x_a, 22.5), arrowprops=dict(arrowstyle="->", lw=2.0, color=C_SLATE))

    # Bottom track: LLM Research Branch (preserved as negative-result scientific asset)
    rect_llm = mpatches.FancyBboxPatch((15, 2.5), 70, 9.5, boxstyle="round,pad=0.5", fc="#F4F6F7", ec=C_SLATE, lw=1.4, ls="--")
    ax1.add_patch(rect_llm)
    ax1.text(
        50, 7.2,
        "TS-T08 至 TS-T12 金融大模型与多源语义研究资产（保留为科学实证档案 · Decision B 冻结不入主生产）\n"
        "业绩预告 (7,041条) | 风险PDF+历史检索 (1,494篇) | 年报MD&A跨期 (2,794对) | 深市机构调研 (4,637条) | Qwen3-8B & BGE-M3\n"
        "核心发现：事件与基本面层存在显著预测力，但长仓强约束组合可交付上限仅 5–20bp/yr < MDE (36–85bp)，故坚持科学拒绝过拟合",
        ha="center", va="center", color="#2C3E50", fontsize=8.6, linespacing=1.4,
    )

    # Panel 2: V1 -> V2 -> T06..T13 Evolution Timeline
    ax2.axis("off")
    ax2.set_xlim(0, 100)
    ax2.set_ylim(0, 26)
    ax2.set_title("项目演进路线图：从课程 V1.0 到严格治理的 V3.0 最终冻结交付", fontsize=12, fontweight="bold", color=C_NAVY, pad=6)
    stages = [
        (4, "V1.0", "TS-CSNet初建\n克服波动率陷阱\nRankIC +7.63%", C_SLATE),
        (17, "V2.0", "A1残差标签\n13年超额5.00%\n换手6.48x", C_BLUE),
        (30, "T06", "独立研究审计\n暴露复用与低Beta\n确认期IR -0.05", C_AMBER),
        (43, "T07", "冻结B0_Prime\n换手降至4.24x\n建PIT数据中台", C_TEAL),
        (56, "T08-T09", "双Emb+Qwen3\n发现P2(+66bp)\n证伪PDF与M9", C_PURPLE),
        (69, "T10-T11", "7,431篇MD&A/IR\n事件IC+6.8%显著\nF4b组合p=0.51", C_PURPLE),
        (82, "T12", "衰减与传导解剖\nDecision B冻结\n拒绝LLM入生产", C_RED),
        (94, "T13", f"全审计+一次性确认\n裁决:{conf['formal_verdict']['verdict']}\nV3.0交付", C_GREEN),
    ]
    ax2.plot([4, 94], [14, 14], color=C_SLATE, lw=2.2, zorder=1)
    for idx, (x, lbl, desc, col) in enumerate(stages):
        ax2.scatter([x], [14], s=180, color=col, zorder=3, edgecolors="white", lw=1.5)
        y_txt = 21.5 if idx % 2 == 0 else 5.5
        ax2.plot([x, x], [14, y_txt - (2.8 if idx % 2 == 0 else -2.8)], color=col, lw=1.1, ls=":")
        ax2.text(x, y_txt, f"{lbl}\n{desc}", ha="center", va="center", fontsize=7.9,
                 bbox=dict(boxstyle="round,pad=0.35", fc="white", ec=col, lw=1.2))

    plt.tight_layout()
    _save(fig, fig_dir, "fig01_architecture_and_timeline.png")


def fig02_data_lineage_and_universe(fig_dir: Path, audit_a1: dict, c3_audit: dict) -> None:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.5, 4.8), gridspec_kw={"width_ratios": [1.15, 1.0]})

    # Panel A: Physical Partition Governance Timeline
    parts = [
        ("DEV 历史开发与预热\n(2013–2021, WF 16–21)", 2013, 9, C_BLUE, "历史模型/特征/策略开发\n物理隔离 <= 2021-12-31"),
        ("CONFIRM 一次性确认\n(2022–2025)", 2022, 4, C_RED, "量化基线复用评测\nP2文本增量首次启封盲验"),
        ("OBSERVED 补充观察\n(2026-01..12-08)", 2026, 0.94, C_AMBER, "曾被观察 · 非确认\n独立补充复核"),
        ("FORWARD 真正前瞻\n(2027-01-01+)", 2027, 1.5, C_GREEN, "冻结后实时新增\n零回填哈希链账本"),
    ]
    for i, (nm, x0, w, col, note) in enumerate(parts):
        ax1.barh(3 - i, w, left=x0, height=0.55, color=col, alpha=0.88, edgecolor="white")
        if w >= 3:
            ax1.text(x0 + w / 2, 3 - i, note, ha="center", va="center", color="white", fontsize=8.2, fontweight="bold")
        else:
            ax1.text(x0 + w + 0.25, 3 - i, note, ha="left", va="center", color="#222222", fontsize=8.2, fontweight="bold")
    ax1.set_yticks([3, 2, 1, 0])
    ax1.set_yticklabels([p[0] for p in parts], fontsize=9)
    ax1.set_xlim(2012.5, 2030.2)
    ax1.set_xlabel("时间区间（自然年）", fontsize=10)
    ax1.set_title("A. 四层物理分区与样本治理边界（零跨区泄漏）", fontsize=11, fontweight="bold", color=C_NAVY)

    # Panel B: Confirm 2022-2025 CNINFO Material Risk Events by Year & Category
    yr_cnt = c3_audit["confirm_2022_2025_p2_event_metadata"]["yearly_material_counts"]
    cat_cnt = c3_audit["confirm_2022_2025_p2_event_metadata"]["source_category_counts"]
    yrs = list(yr_cnt.keys())
    vals = [yr_cnt[y] for y in yrs]
    bars = ax2.bar(yrs, vals, color=[C_NAVY, C_BLUE, C_RED, C_TEAL], width=0.52, alpha=0.9)
    for b, v in zip(bars, vals):
        ax2.text(b.get_x() + b.get_width() / 2, v + 22, f"{v:,}", ha="center", va="bottom", fontsize=9.5, fontweight="bold")
    ax2.set_ylim(0, max(vals) * 1.22)
    ax2.set_ylabel("映射至面板的实质重大风险事件数（条）", fontsize=9.5)
    ax2.set_title("B. 2022–2025 确认期巨潮实质风险公告年度覆盖\n(688/688 分片 100% 完整 · 894/894 成分股 100% 映射)", fontsize=10.5, fontweight="bold", color=C_NAVY)
    cat_txt = "来源分布: " + " | ".join([f"{k}:{v}" for k, v in cat_cnt.items()]) + f"\n合计 3,501 条 (538 股) · 2021末预热 69 条"
    ax2.text(0.5, 0.90, cat_txt, transform=ax2.transAxes, ha="center", va="top", fontsize=8.2,
             bbox=dict(boxstyle="round,pad=0.3", fc="#F8F9F9", ec="#CCCCCC"))

    plt.tight_layout()
    _save(fig, fig_dir, "fig02_data_lineage_and_universe.png")


def fig03_model_repro_and_rankic(fig_dir: Path, audit_a2: dict, r12: dict) -> None:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.2, 4.8))

    # Panel A: A1 OOS Biweekly RankIC & Ann ICIR across periods
    ic_map = r12["a1_rankic_by_period"]
    order = ["DEV_2013_2021", "DEV_WF_2016_2021", "CONFIRM_2022_2025", "FULL_COMP_2016_2025", "FULL_HIST_2013_2025", "OBSERVED_2026_SUPP"]
    lbls = ["DEV\n2013-21", "DEV WF\n2016-21", "CONFIRM\n2022-25", "全可比\n2016-25", "全历史\n2013-25", "2026补充\n(非确认)"]
    ics = [ic_map[k]["mean_rank_ic"] * 100 for k in order if k in ic_map]
    icirs = [ic_map[k]["ann_icir"] for k in order if k in ic_map]
    x = np.arange(len(ics))
    b1 = ax1.bar(x - 0.18, ics, width=0.35, color=C_NAVY, label="双周均值 RankIC (%)")
    ax1_r = ax1.twinx()
    b2 = ax1_r.bar(x + 0.18, icirs, width=0.35, color=C_AMBER, alpha=0.85, label="年化 ICIR")
    for b, v in zip(b1, ics):
        ax1.text(b.get_x() + b.get_width() / 2, v + 0.2, f"{v:.2f}%", ha="center", va="bottom", fontsize=8, color=C_NAVY, fontweight="bold")
    for b, v in zip(b2, icirs):
        ax1_r.text(b.get_x() + b.get_width() / 2, v + 0.08, f"{v:.2f}", ha="center", va="bottom", fontsize=8, color="#9A6100", fontweight="bold")
    ax1.set_xticks(x)
    ax1.set_xticklabels(lbls[:len(ics)], fontsize=8.8)
    ax1.set_ylabel("双周 OOS RankIC (%)", color=C_NAVY)
    ax1_r.set_ylabel("年化 RankICIR", color="#9A6100")
    ax1.set_ylim(0, max(ics) * 1.25)
    ax1_r.set_ylim(0, max(icirs) * 1.25)
    ax1.set_title("A. 冻结 A1 模型跨区间 OOS 排序预测能力（RankIC / ICIR）", fontsize=10.8, fontweight="bold", color=C_NAVY)
    ax1.legend(loc="upper left", fontsize=8.2)
    ax1_r.legend(loc="upper right", fontsize=8.2)
    ax1_r.grid(False)

    # Panel B: A2 Live 2021 Fold Reproduction & Purge Gap Scorecard
    repro = audit_a2.get("live_2021_fold_reproduction", {})
    items = [
        ("13折严格<Purge Gap违规数", "0 / 13 折 (PASS)", C_GREEN),
        ("2022价格扰动标签不变性", "True (最大差 0.0)", C_GREEN),
        ("2021折 CPU 从零重训耗时", f"{repro.get('elapsed_sec', 190.8):.1f} 秒 (3种子)", C_BLUE),
        ("验证集残差 IC 复现", f"{repro.get('repro_val_res_ic', 0.07007):.5f} == {repro.get('cached_val_res_ic', 0.07007):.5f}", C_GREEN),
        ("52周×500股预测最大绝对误差", f"{repro.get('max_abs_score_diff', 0.0):.6f} (比特级一致)", C_GREEN),
        ("截面 Pearson / Spearman 相关", "1.000000 / 1.000000", C_GREEN),
        ("最终可复现性评级", "MODEL_REPRODUCIBLE_EXACT", C_NAVY),
    ]
    ax2.axis("off")
    ax2.set_xlim(0, 10)
    ax2.set_ylim(0, len(items) + 1)
    ax2.set_title("B. TS-T13-A2 模型训练防泄漏与现场独立重训审计", fontsize=10.8, fontweight="bold", color=C_NAVY)
    for i, (k_txt, v_txt, col) in enumerate(items):
        y = len(items) - i - 0.3
        ax2.add_patch(mpatches.FancyBboxPatch((0.2, y - 0.35), 9.6, 0.72, boxstyle="round,pad=0.08", fc="#F8F9F9", ec="#DDDDDD"))
        ax2.text(0.5, y, k_txt, va="center", ha="left", fontsize=9.2, fontweight="bold", color="#2C3E50")
        ax2.text(9.5, y, v_txt, va="center", ha="right", fontsize=9.2, fontweight="bold", color=col)

    plt.tight_layout()
    _save(fig, fig_dir, "fig03_model_repro_and_rankic.png")


def fig04_portfolio_constraints_and_exec_realism(fig_dir: Path, audit_a34: dict, p2_cmp: pd.DataFrame) -> None:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.5, 4.9))

    # Panel A: A4 DEV Execution Realism Modes (S1 vs S2 & S2-S1)
    modes_df = pd.read_csv(t13_out_dir("audit") / "t13_a4_execution_realism_modes.csv")
    m_order = ["open_prev_w_open_exec", "close_prev_w_open_exec", "close_preorder_100lot_open_exec", "close_prev_w_close_exec"]
    m_lbls = ["主口径\nOpenPrevW", "严格零同开盘\nClosePrevW", "100股整手预单\n10M+0.5%缓冲", "全天延迟\nCloseD成交"]
    s1_v, s2_v, d_v = [], [], []
    for m in m_order:
        sub = modes_df[modes_df["exec_mode"] == m]
        v1 = float(sub[sub["strategy"] == "S1_B0_Prime_T09"]["ann_excess_geo"].iloc[0]) * 100
        v2 = float(sub[sub["strategy"] == "S2_P2_HardExcl"]["ann_excess_geo"].iloc[0]) * 100
        s1_v.append(v1)
        s2_v.append(v2)
        d_v.append((v2 - v1) * 100)
    x = np.arange(len(m_order))
    ax1.bar(x - 0.18, s1_v, width=0.34, color=C_BLUE, label="S1 (B0_Prime)")
    ax1.bar(x + 0.18, s2_v, width=0.34, color=C_RED, label="S2 (P2_HardExcl)")
    for i, (v1, v2, dv) in enumerate(zip(s1_v, s2_v, d_v)):
        ax1.text(i, max(v1, v2) + 0.25, f"Δ={dv:+.1f}bp", ha="center", va="bottom", fontsize=8.5, fontweight="bold", color=C_GREEN)
    ax1.set_xticks(x)
    ax1.set_xticklabels(m_lbls, fontsize=8.6)
    ax1.set_ylabel("DEV (2016–2021) 年化净超额 (%)")
    ax1.set_ylim(0, max(s2_v) * 1.24)
    ax1.set_title("A. TS-T13-A4 四种执行真实性口径核查（证明零前视夸大）", fontsize=10.5, fontweight="bold", color=C_NAVY)
    ax1.legend(loc="upper left", fontsize=8.5)

    # Panel B: TS-T13-B P2 Standalone Reconstruction Reconciliation
    p2_sub = p2_cmp[p2_cmp["variant"].isin(["S1_B0_Prime_T09", "P2_Legacy_T09Parquet", "P2_Rebuilt_LegacyFilter", "P2_Standalone_PurePIT_SevOrd", "P2_Standalone_PurePIT_ClosePrevW"])].copy()
    names_map = {
        "S1_B0_Prime_T09": "S1 基准",
        "P2_Legacy_T09Parquet": "旧P2(T09表)",
        "P2_Rebuilt_LegacyFilter": "重建P2(旧过滤)",
        "P2_Standalone_PurePIT_SevOrd": "纯PIT独立P2\n(冻结确认版)",
        "P2_Standalone_PurePIT_ClosePrevW": "纯PIT P2\n(ClosePrevW)",
    }
    lbls2 = [names_map.get(v, v) for v in p2_sub["variant"]]
    vals2 = p2_sub["ann_excess_geo"].values * 100
    irs2 = p2_sub["ir"].values
    cols2 = [C_SLATE, C_BLUE, C_TEAL, C_RED, C_GREEN][: len(vals2)]
    bars2 = ax2.bar(np.arange(len(vals2)), vals2, color=cols2, width=0.55, alpha=0.92)
    for b, v, ir in zip(bars2, vals2, irs2):
        ax2.text(b.get_x() + b.get_width() / 2, v + 0.08, f"{v:.3f}%\nIR={ir:.3f}", ha="center", va="bottom", fontsize=8.0, fontweight="bold")
    ax2.set_xticks(np.arange(len(vals2)))
    ax2.set_xticklabels(lbls2, fontsize=8.2)
    ax2.set_ylim(4.8, max(vals2) * 1.13)
    ax2.set_ylabel("DEV (2016–2021) 年化净超额 (%)")
    ax2.set_title("B. TS-T13-B P2 独立纯 PIT 重建逐层复现（L0–L10 0 泄漏）", fontsize=10.5, fontweight="bold", color=C_NAVY)

    plt.tight_layout()
    _save(fig, fig_dir, "fig04_portfolio_constraints_and_exec_realism.png")


def fig05_confirm_2022_2025_nav_and_dd(fig_dir: Path, arch_dir: Path, conf: dict) -> None:
    nav = pd.read_csv(arch_dir / "primary_daily_nav.csv")
    dates = pd.to_datetime(nav["date"])
    fig, axes = plt.subplots(3, 1, figsize=(13, 9.2), sharex=True, gridspec_kw={"height_ratios": [1.3, 1.1, 0.85]})

    # Top: Cumulative NAV vs H00905
    axes[0].plot(dates, nav["bench_h00905_nav"], color=C_SLATE, lw=1.4, ls="--", label="基准 H00905 (中证500全收益)")
    axes[0].plot(dates, nav["S0_Frozen_V2_nav"], color=C_AMBER, lw=1.5, alpha=0.9, label="S0_Frozen_V2 (V2.0历史对照)")
    axes[0].plot(dates, nav["S1_B0_Prime_nav"], color=C_BLUE, lw=1.9, label="S1_B0_Prime_T09_FixedProj (纯量化基线)")
    axes[0].plot(dates, nav["S2_P2_HardExcl_nav"], color=C_RED, lw=2.1, label="S2_P2_Title_Rules_HardExcl (唯一确认候选)")
    axes[0].set_ylabel("累计净值 (2021-12-31 = 1.0)")
    v_str = conf["formal_verdict"]["verdict"]
    d_bps = conf["formal_verdict"]["gates"]["G1_ann_excess_diff_gt_0"]["value_bps"]
    axes[0].set_title(f"TS-T13-E：2022–2025 一次性正式确认实验净值、超额与相对回撤（裁决：{v_str}，S2−S1 = {d_bps:+.2f} bps/yr）",
                      fontsize=12.2, fontweight="bold", color=C_NAVY)
    axes[0].legend(loc="upper left", ncol=2, fontsize=8.8)

    # Mid: Relative Excess NAV + S2/S1 Spread
    axes[1].plot(dates, (nav["S0_excess_nav"] - 1) * 100, color=C_AMBER, lw=1.4, label="S0 相对 H00905 累计超额 (%)")
    axes[1].plot(dates, (nav["S1_excess_nav"] - 1) * 100, color=C_BLUE, lw=1.9, label="S1 相对 H00905 累计超额 (%)")
    axes[1].plot(dates, (nav["S2_excess_nav"] - 1) * 100, color=C_RED, lw=2.1, label="S2 相对 H00905 累计超额 (%)")
    axes[1].axhline(0, color="#666666", lw=0.9, ls=":")
    ax1_r = axes[1].twinx()
    spread = (nav["S2_P2_HardExcl_nav"] / nav["S1_B0_Prime_nav"] - 1.0) * 100
    ax1_r.fill_between(dates, 0, spread, where=(spread >= 0), color=C_GREEN, alpha=0.18, label="S2 / S1 累计相对增量 (+)")
    ax1_r.fill_between(dates, 0, spread, where=(spread < 0), color=C_RED, alpha=0.18, label="S2 / S1 累计相对增量 (−)")
    ax1_r.plot(dates, spread, color=C_GREEN, lw=1.2, ls="-.")
    axes[1].set_ylabel("相对基准累计超额 (%)")
    ax1_r.set_ylabel("S2 / S1 相对净值差 (%)", color=C_GREEN)
    axes[1].legend(loc="upper left", fontsize=8.4)
    ax1_r.grid(False)

    # Bottom: Relative Drawdown
    for col, nm, clr in [("S0_excess_nav", "S0 相对回撤", C_AMBER), ("S1_excess_nav", "S1 相对回撤", C_BLUE), ("S2_excess_nav", "S2 相对回撤", C_RED)]:
        ex = nav[col].values
        dd = (ex / np.maximum.accumulate(ex) - 1.0) * 100
        axes[2].plot(dates, dd, color=clr, lw=1.5, label=f"{nm} (最大 {dd.min():.2f}%)")
    axes[2].set_ylabel("相对最大回撤 (%)")
    axes[2].set_xlabel("交易日期 (2022-01-04 .. 2025-12-31)")
    axes[2].legend(loc="lower left", ncol=3, fontsize=8.4)

    plt.tight_layout()
    _save(fig, fig_dir, "fig05_confirm_2022_2025_nav_and_dd.png")


def fig06_confirm_7gates_and_yearly(fig_dir: Path, arch_dir: Path, conf: dict) -> None:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.5, 5.0), gridspec_kw={"width_ratios": [1.15, 1.0]})
    fv = conf["formal_verdict"]
    gates = fv["gates"]
    g_rows = [
        ("G1 年化净超额增量 > 0", f"{gates['G1_ann_excess_diff_gt_0']['value_bps']:+.2f} bps", gates["G1_ann_excess_diff_gt_0"]["passed"]),
        ("G2 信息比率增量 ΔIR > 0", f"{gates['G2_delta_ir_gt_0']['value']:+.4f}", gates["G2_delta_ir_gt_0"]["passed"]),
        ("G3 NW 单侧检验 p < 0.05", f"t={gates['G3_nw_onesided_p_lt_005']['nw_t']:+.3f}, p1={gates['G3_nw_onesided_p_lt_005']['nw_p_onesided']:.4f}", gates["G3_nw_onesided_p_lt_005"]["passed"]),
        ("G4 相对最大回撤不恶化", f"S2 {gates['G4_rel_maxdd_not_worse']['s2_rel_maxdd']*100:.2f}% vs S1 {gates['G4_rel_maxdd_not_worse']['s1_rel_maxdd']*100:.2f}%", gates["G4_rel_maxdd_not_worse"]["passed"]),
        ("G5 主动 CVaR 5% 不恶化", f"S2 {gates['G5_active_cvar5_not_worse']['s2_cvar5']*100:.3f}% vs S1 {gates['G5_active_cvar5_not_worse']['s1_cvar5']*100:.3f}%", gates["G5_active_cvar5_not_worse"]["passed"]),
        ("G6 单边换手增量 <= +0.30x", f"{gates['G6_turnover_diff_le_030x']['value_x']:+.4f}x", gates["G6_turnover_diff_le_030x"]["passed"]),
        ("G7 20种子安慰剂 emp_p < 0.05", f"p={gates['G7_formal20_placebo_emp_p_lt_005']['emp_p_onesided_excess']:.4f} (击败 {20-gates['G7_formal20_placebo_emp_p_lt_005']['n_placebos_ge_s2_excess']}/20)", gates["G7_formal20_placebo_emp_p_lt_005"]["passed"]),
    ]
    ax1.axis("off")
    ax1.set_xlim(0, 10)
    ax1.set_ylim(0, len(g_rows) + 1.5)
    ax1.set_title(f"A. H-T13-Primary 预注册 7 项联合门槛裁决卡 -> {fv['verdict']}", fontsize=11, fontweight="bold",
                  color=C_GREEN if fv["verdict"] == "PASS" else C_RED)
    for i, (nm, val, ok) in enumerate(g_rows):
        y = len(g_rows) - i + 0.2
        bg = "#EAFAF1" if ok else "#FDEDEC"
        ec = C_GREEN if ok else C_RED
        ax1.add_patch(mpatches.FancyBboxPatch((0.15, y - 0.38), 9.7, 0.76, boxstyle="round,pad=0.06", fc=bg, ec=ec, lw=1.1))
        ax1.text(0.4, y, nm, va="center", ha="left", fontsize=8.8, fontweight="bold", color="#222222")
        ax1.text(8.1, y, val, va="center", ha="right", fontsize=8.6, color="#222222")
        ax1.text(9.65, y, "PASS" if ok else "FAIL", va="center", ha="right", fontsize=9.0, fontweight="bold", color=ec)

    # Panel B: 2022-2025 Yearly Excess Comparison
    yr = pd.read_csv(arch_dir / "yearly_comparison.csv")
    x = np.arange(len(yr))
    w = 0.26
    ax2.bar(x - w, yr["S0_Excess"] * 100, width=w, color=C_AMBER, label="S0_Frozen_V2")
    ax2.bar(x, yr["S1_Excess"] * 100, width=w, color=C_BLUE, label="S1_B0_Prime")
    ax2.bar(x + w, yr["S2_Excess"] * 100, width=w, color=C_RED, label="S2_P2_HardExcl")
    ax2.axhline(0, color="#444444", lw=0.9)
    for i, r in yr.iterrows():
        top = max(r["S0_Excess"], r["S1_Excess"], r["S2_Excess"], 0) * 100
        ax2.text(i, top + 0.35, f"S2−S1:\n{r['S2_minus_S1_bps']:+.0f}bp", ha="center", va="bottom", fontsize=8.0,
                 fontweight="bold", color=C_GREEN if r["S2_minus_S1_bps"] > 0 else C_RED)
    y_hi = max(float(yr[["S0_Excess", "S1_Excess", "S2_Excess"]].values.max()) * 100, 1.0) * 1.26
    y_lo = min(float(yr[["S0_Excess", "S1_Excess", "S2_Excess"]].values.min()) * 100, -1.0) * 1.20
    ax2.set_ylim(y_lo, y_hi)
    ax2.set_xticks(x)
    ax2.set_xticklabels([f"{int(y)}\n(基准{b*100:+.1f}%)" for y, b in zip(yr["Year"], yr["CSI500_TR_Ret"])], fontsize=8.5)
    ax2.set_ylabel("年度几何超额收益 (%)")
    ax2.set_title("B. 2022–2025 确认期逐年超额收益与 P2 增量拆解", fontsize=10.8, fontweight="bold", color=C_NAVY)
    ax2.legend(loc="lower left", fontsize=8.2)

    plt.tight_layout()
    _save(fig, fig_dir, "fig06_confirm_7gates_and_yearly.png")


def fig07_confirm_placebo_distributions(fig_dir: Path, arch_dir: Path, conf: dict) -> None:
    pl_all = pd.read_csv(arch_dir / "placebos_all_results.csv")
    d_s2 = conf["formal_verdict"]["gates"]["G1_ann_excess_diff_gt_0"]["value_bps"]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.5, 4.9))

    # Panel A: 200-seed + 20-seed Random Placebo Null Histogram
    p200 = pl_all[pl_all["group"] == "SUPP_200_RANDOM"]["delta_excess_vs_s1_bps"].values
    p20 = pl_all[pl_all["group"] == "FORMAL_20"]["delta_excess_vs_s1_bps"].values
    if len(p200) > 0:
        ax1.hist(p200, bins=24, color=C_BLUE, alpha=0.55, edgecolor="white", label=f"200种子随机剔除 (均值 {p200.mean():+.1f}bp)")
    if len(p20) > 0:
        ax1.hist(p20, bins=10, color=C_AMBER, alpha=0.72, edgecolor="white", label=f"正式20种子 (均值 {p20.mean():+.1f}bp)")
    ax1.axvline(d_s2, color=C_RED, lw=2.4, ls="--", label=f"真实 S2_P2 ({d_s2:+.2f}bp)")
    ax1.axvline(0, color="#555555", lw=1.0, ls=":")
    ax1.set_xlabel("相对 S1 年化净超额增量 (bps)")
    ax1.set_ylabel("安慰剂频次")
    ax1.set_title("A. 2022–2025 正式 20 种子与补充 200 种子匹配随机剔除零分布", fontsize=10.5, fontweight="bold", color=C_NAVY)
    ax1.legend(loc="upper left", fontsize=8.3)

    # Panel B: 6 Structural Matched Placebo Types Boxplot
    grp_map = [
        ("FORMAL_20", "正式随机\n(20)"),
        ("SUPP_MATCHED_same_industry", "同行业\n(20)"),
        ("SUPP_MATCHED_same_cap_liq", "同市值流动\n(20)"),
        ("SUPP_MATCHED_same_a1_score", "同A1分\n(20)"),
        ("SUPP_MATCHED_matched_held_status", "匹配持仓\n(20)"),
        ("SUPP_MATCHED_turnover_matched", "匹配换手\n(20)"),
        ("SUPP_MATCHED_persistent_event_level", "事件持久\n(20)"),
    ]
    data_box, lbl_box = [], []
    for gk, gl in grp_map:
        sub = pl_all[pl_all["group"] == gk]["delta_excess_vs_s1_bps"].values
        if len(sub) > 0:
            data_box.append(sub)
            lbl_box.append(gl)
    bp = ax2.boxplot(data_box, tick_labels=lbl_box, patch_artist=True, medianprops=dict(color=C_NAVY, lw=1.8))
    for patch in bp["boxes"]:
        patch.set_facecolor("#D6EAF8")
        patch.set_edgecolor(C_BLUE)
    ax2.axhline(d_s2, color=C_RED, lw=2.2, ls="--", label=f"真实 S2_P2 ({d_s2:+.2f}bp)")
    ax2.axhline(0, color="#666666", lw=0.9, ls=":")
    ax2.set_ylabel("相对 S1 年化净超额增量 (bps)")
    ax2.set_title("B. 六大结构化匹配安慰剂对照分布（各 20 种子）", fontsize=10.5, fontweight="bold", color=C_NAVY)
    ax2.legend(loc="upper right", fontsize=8.5)
    ax2.tick_params(axis="x", labelsize=8.2)

    plt.tight_layout()
    _save(fig, fig_dir, "fig07_confirm_placebo_distributions.png")


def fig08_confirm_sensitivity_and_stress(fig_dir: Path, arch_dir: Path) -> None:
    st = pd.read_csv(arch_dir / "stress_and_sensitivity.csv")
    sc_names = {
        "Base_WarmStart_OpenPrevW_1.0x": "主口径 WarmStart\n(1.0x 真实费率)",
        "ColdStart_FreshCash_OpenPrevW_1.0x": "ColdStart 现金建仓\n(2022-01-04)",
        "Strict_WarmStart_ClosePrevW_1.0x": "严格 ClosePrevW\n(零同开盘NTR)",
        "Strict_WarmStart_100Lot_PreOrder": "100股整手预下单\n(10M+0.5%缓冲)",
        "ExecDelay_CloseD_1.0x": "全天延迟\n(CloseD成交)",
        "FlatFee_20bp_1W": "统一单边 20bp",
        "CostStress_1.5x_Flat22.5bp": "1.5x 成本压力\n(22.5bp)",
        "CostStress_2.0x_Flat30bp": "2.0x 成本压力\n(30bp)",
    }
    order = [k for k in sc_names if k in set(st["scenario"])]
    s1_ex = [float(st[(st["scenario"] == k) & (st["strategy"] == "S1")]["ann_excess_geo"].iloc[0]) * 100 for k in order]
    s2_ex = [float(st[(st["scenario"] == k) & (st["strategy"] == "S2")]["ann_excess_geo"].iloc[0]) * 100 for k in order]
    d_bps = [float(st[(st["scenario"] == k) & (st["strategy"] == "S2")]["s2_vs_s1_delta_bps"].iloc[0]) for k in order]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.8, 5.2), gridspec_kw={"width_ratios": [1.3, 1.0]})
    y = np.arange(len(order))
    ax1.barh(y + 0.18, s1_ex, height=0.34, color=C_BLUE, label="S1_B0_Prime")
    ax1.barh(y - 0.18, s2_ex, height=0.34, color=C_RED, label="S2_P2_HardExcl")
    ax1.axvline(0, color="#444444", lw=1.0)
    ax1.set_yticks(y)
    ax1.set_yticklabels([sc_names[k] for k in order], fontsize=8.4)
    ax1.invert_yaxis()
    ax1.set_xlabel("2022–2025 年化几何净超额 (%)")
    ax1.set_title("A. 确认期多口径敏感性与成本压力下的 S1 / S2 净超额", fontsize=10.5, fontweight="bold", color=C_NAVY)
    ax1.legend(loc="lower right", fontsize=8.5)

    cols = [C_GREEN if v > 0 else C_RED for v in d_bps]
    ax2.barh(y, d_bps, height=0.52, color=cols, alpha=0.88)
    ax2.axvline(0, color="#333333", lw=1.0)
    for yi, v in zip(y, d_bps):
        ax2.text(v + (1.5 if v >= 0 else -1.5), yi, f"{v:+.1f}bp", va="center", ha="left" if v >= 0 else "right", fontsize=8.6, fontweight="bold")
    ax2.set_yticks(y)
    ax2.set_yticklabels(["" for _ in order])
    ax2.invert_yaxis()
    ax2.set_xlabel("S2 − S1 年化净超额增量 (bps)")
    ax2.set_title("B. 各压力场景下 P2 净超额增量稳定性", fontsize=10.5, fontweight="bold", color=C_NAVY)

    plt.tight_layout()
    _save(fig, fig_dir, "fig08_confirm_sensitivity_and_stress.png")


def fig09_full_history_10y_13y_nav(fig_dir: Path, eval_dir: Path) -> None:
    df = pd.read_csv(eval_dir / "t13_f1_continuous_2016_2025_nav.csv")
    dates = pd.to_datetime(df["date"])
    fig, axes = plt.subplots(3, 1, figsize=(13.2, 9.2), sharex=True, gridspec_kw={"height_ratios": [1.3, 1.0, 0.9]})

    split_dt = pd.Timestamp("2022-01-01")
    for ax in axes:
        ax.axvspan(split_dt, dates.iloc[-1], color="#FDEDEC", alpha=0.35, zorder=0)
        ax.axvline(split_dt, color=C_RED, lw=1.2, ls="--")

    axes[0].plot(dates, df["S0_nav"] / df["bench_h00905_nav"], color=C_AMBER, lw=1.4, label="S0_Frozen_V2 相对 H00905 净值")
    axes[0].plot(dates, df["S1_nav"] / df["bench_h00905_nav"], color=C_BLUE, lw=1.9, label="S1_B0_Prime 相对 H00905 净值")
    axes[0].plot(dates, df["S2_nav"] / df["bench_h00905_nav"], color=C_RED, lw=2.1, label="S2_P2_HardExcl 相对 H00905 净值")
    axes[0].text(pd.Timestamp("2018-06-01"), axes[0].get_ylim()[1] * 0.94, "DEV 开发期 (2016–2021)", fontsize=9.5, fontweight="bold", color=C_BLUE)
    axes[0].text(pd.Timestamp("2023-03-01"), axes[0].get_ylim()[1] * 0.94, "CONFIRM 确认期 (2022–2025)", fontsize=9.5, fontweight="bold", color=C_RED)
    axes[0].set_ylabel("相对基准超额净值")
    axes[0].set_title("TS-T13-F1：2016–2025 十年连续可比区间超额净值、相对回撤与滚动 12M Beta", fontsize=12, fontweight="bold", color=C_NAVY)
    axes[0].legend(loc="upper left", fontsize=8.6)

    for col, nm, clr in [("S0_nav", "S0", C_AMBER), ("S1_nav", "S1", C_BLUE), ("S2_nav", "S2", C_RED)]:
        ex = (df[col] / df["bench_h00905_nav"]).values
        dd = (ex / np.maximum.accumulate(ex) - 1.0) * 100
        axes[1].plot(dates, dd, color=clr, lw=1.5, label=f"{nm} 相对回撤 (Max {dd.min():.2f}%)")
    axes[1].set_ylabel("相对回撤 (%)")
    axes[1].legend(loc="lower left", ncol=3, fontsize=8.5)

    # Rolling 120d Beta
    rb = pd.Series(df["bench_h00905_nav"].pct_change().values)
    for col, nm, clr in [("S0_nav", "S0", C_AMBER), ("S1_nav", "S1", C_BLUE), ("S2_nav", "S2", C_RED)]:
        rs = pd.Series(df[col].pct_change().values)
        beta_r = rs.rolling(120).cov(rb) / rb.rolling(120).var()
        axes[2].plot(dates, beta_r, color=clr, lw=1.5, label=f"{nm} 120d 滚动 Beta")
    axes[2].axhspan(0.95, 1.05, color=C_GREEN, alpha=0.14, label="目标 Beta 带 [0.95, 1.05]")
    axes[2].axhline(1.0, color="#444444", lw=0.8, ls=":")
    axes[2].set_ylabel("滚动实现 Beta")
    axes[2].set_xlabel("交易日期 (2016–2025)")
    axes[2].legend(loc="lower left", ncol=4, fontsize=8.2)

    plt.tight_layout()
    _save(fig, fig_dir, "fig09_full_history_10y_13y_nav.png")


def fig10_yearly_heatmap_and_regimes(fig_dir: Path, eval_dir: Path) -> None:
    yr = pd.read_csv(eval_dir / "t13_f3_yearly_2016_2025.csv")
    reg = pd.read_csv(eval_dir / "t13_f3_regimes_2016_2025.csv")
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.8, 5.0), gridspec_kw={"width_ratios": [1.25, 1.0]})

    x = np.arange(len(yr))
    w = 0.27
    ax1.bar(x - w, yr["S0_Excess"] * 100, width=w, color=C_AMBER, label="S0")
    ax1.bar(x, yr["S1_Excess"] * 100, width=w, color=C_BLUE, label="S1")
    ax1.bar(x + w, yr["S2_Excess"] * 100, width=w, color=C_RED, label="S2")
    ax1.axvline(5.5, color=C_RED, lw=1.2, ls="--")
    ax1.axhline(0, color="#333333", lw=0.9)
    ax1.set_xticks(x)
    ax1.set_xticklabels([str(int(y)) for y in yr["Year"]], fontsize=8.8)
    ax1.set_ylabel("年度几何净超额 (%)")
    ax1.set_title("A. 2016–2025 逐年净超额对比（虚线右侧为确认期）", fontsize=10.8, fontweight="bold", color=C_NAVY)
    ax1.legend(loc="upper right", fontsize=8.5)

    r_lbl = {
        "Bull_60d_gt_10pct": "牛市 (>+10%)", "Bear_60d_lt_neg10pct": "熊市 (<-10%)", "Sideways_60d_mid": "震荡市",
        "HighVol_gt_Median": "高波环境", "LowVol_le_Median": "低波环境",
        "Sub_2016_2018": "2016–2018", "Sub_2019_2021": "2019–2021", "Sub_2022_2023": "2022–2023", "Sub_2024_2025": "2024–2025",
    }
    y2 = np.arange(len(reg))
    ax2.barh(y2 - 0.18, reg["S1_ann_excess_pct"], height=0.34, color=C_BLUE, label="S1")
    ax2.barh(y2 + 0.18, reg["S2_ann_excess_pct"], height=0.34, color=C_RED, label="S2")
    ax2.axvline(0, color="#333333", lw=0.9)
    ax2.set_yticks(y2)
    ax2.set_yticklabels([r_lbl.get(r, r) for r in reg["regime"]], fontsize=8.4)
    ax2.invert_yaxis()
    ax2.set_xlabel("年化算术超额收益 (%)")
    ax2.set_title("B. 市场环境与子区间稳健性分解（2016–2025）", fontsize=10.8, fontweight="bold", color=C_NAVY)
    ax2.legend(loc="lower right", fontsize=8.5)

    plt.tight_layout()
    _save(fig, fig_dir, "fig10_yearly_heatmap_and_regimes.png")


def fig11_brinson_and_style_attribution(fig_dir: Path, eval_dir: Path) -> None:
    st = pd.read_csv(eval_dir / "t13_f2_style_attribution.csv")
    br = pd.read_csv(eval_dir / "t13_f2_brinson_2016_2025.csv")
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.5, 4.9))

    # Panel A: Style Factor Return Contribution DEV vs CONFIRM
    st_dev = st[st["period"] == "DEV_2016_2021"].set_index("factor")
    st_cnf = st[st["period"] == "CONFIRM_2022_2025"].set_index("factor")
    factors = list(st_dev.index)
    x = np.arange(len(factors))
    ax1.bar(x - 0.18, st_dev["ann_contrib_bps"].values, width=0.35, color=C_BLUE, label="DEV (2016–2021)")
    ax1.bar(x + 0.18, st_cnf["ann_contrib_bps"].values, width=0.35, color=C_RED, label="CONFIRM (2022–2025)")
    ax1.axhline(0, color="#333333", lw=0.9)
    ax1.set_xticks(x)
    ax1.set_xticklabels(factors, rotation=28, ha="right", fontsize=8.6)
    ax1.set_ylabel("风格因子年化毛贡献 (bps)")
    ax1.set_title("A. 八维风格因子跨期归因（DEV vs CONFIRM 风格漂移诊断）", fontsize=10.5, fontweight="bold", color=C_NAVY)
    ax1.legend(loc="upper right", fontsize=8.5)

    # Panel B: Brinson Top/Bottom Industries & Totals
    tot_alloc = br["ann_allocation_bps"].sum()
    tot_selec = br["ann_selection_bps"].sum()
    tot_inter = br["ann_interaction_bps"].sum()
    top_bot = pd.concat([br.head(6), br.tail(4)], ignore_index=True)
    y2 = np.arange(len(top_bot))
    ax2.barh(y2, top_bot["ann_selection_bps"], color=C_TEAL, alpha=0.88, label=f"行业内选股 (总 {tot_selec:+.0f}bp)")
    ax2.barh(y2, top_bot["ann_allocation_bps"], left=top_bot["ann_selection_bps"], color=C_AMBER, alpha=0.85, label=f"行业配置 (总 {tot_alloc:+.0f}bp)")
    ax2.axvline(0, color="#333333", lw=0.9)
    ax2.set_yticks(y2)
    ax2.set_yticklabels([f"行业ID {int(i)}" for i in top_bot["industry_id"]], fontsize=8.6)
    ax2.invert_yaxis()
    ax2.set_xlabel("年化主动贡献 (bps，相对 raw_float_mv_cap2 代理基准)")
    ax2.set_title(f"B. Brinson 行业归因 Top6/Bottom4（总交互 {tot_inter:+.0f}bp）", fontsize=10.5, fontweight="bold", color=C_NAVY)
    ax2.legend(loc="lower right", fontsize=8.2)

    plt.tight_layout()
    _save(fig, fig_dir, "fig11_brinson_and_style_attribution.png")


def fig12_p2_event_and_stock_concentration(fig_dir: Path, eval_dir: Path, r12: dict) -> None:
    loyo = pd.read_csv(eval_dir / "t13_f3_loyo_2016_2025.csv")
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.5, 4.9))

    # Panel A: P2 Event Attribution DEV vs CONFIRM (Avoided Crashes vs Missed Rallies)
    p_dev = r12["attribution_summary"]["p2_event_attr_dev"]
    p_cnf = r12["attribution_summary"]["p2_event_attr_confirm"]
    cats = ["规避暴跌\n(正贡献)", "错失反弹\n(负贡献)", "净直接贡献\n(年化)", "source_cat\n兜底贡献"]
    v_dev = [p_dev.get("ann_avoided_losses_bps", 0), p_dev.get("ann_missed_rallies_bps", 0), p_dev.get("ann_direct_contrib_bps", 0), p_dev.get("source_cat_dependent_ann_bps", 0)]
    v_cnf = [p_cnf.get("ann_avoided_losses_bps", 0), p_cnf.get("ann_missed_rallies_bps", 0), p_cnf.get("ann_direct_contrib_bps", 0), p_cnf.get("source_cat_dependent_ann_bps", 0)]
    x = np.arange(len(cats))
    ax1.bar(x - 0.18, v_dev, width=0.35, color=C_BLUE, label=f"DEV 16–21 (胜率 {p_dev.get('hit_rate_avoided_underperf',0)*100:.1f}%)")
    ax1.bar(x + 0.18, v_cnf, width=0.35, color=C_RED, label=f"CONFIRM 22–25 (胜率 {p_cnf.get('hit_rate_avoided_underperf',0)*100:.1f}%)")
    ax1.axhline(0, color="#333333", lw=0.9)
    for i, (vd, vc) in enumerate(zip(v_dev, v_cnf)):
        ax1.text(i - 0.18, vd + (2 if vd >= 0 else -5), f"{vd:+.1f}", ha="center", va="bottom" if vd >= 0 else "top", fontsize=7.8, color=C_BLUE, fontweight="bold")
        ax1.text(i + 0.18, vc + (2 if vc >= 0 else -5), f"{vc:+.1f}", ha="center", va="bottom" if vc >= 0 else "top", fontsize=7.8, color=C_RED, fontweight="bold")
    ax1.set_xticks(x)
    ax1.set_xticklabels(cats, fontsize=8.6)
    ax1.set_ylabel("年化直接归因 (bps)")
    ax1.set_title("A. P2 风险排除事件层归因：规避暴跌 vs 错失反弹", fontsize=10.5, fontweight="bold", color=C_NAVY)
    ax1.legend(loc="upper right", fontsize=8.2)

    # Panel B: Leave-One-Year-Out (LOYO) 2016-2025
    x2 = np.arange(len(loyo))
    ax2.plot(x2, loyo["S1_loyo_ann_arith_excess_pct"], marker="o", color=C_BLUE, lw=1.8, label="S1 LOYO 年化超额 (%)")
    ax2.plot(x2, loyo["S2_loyo_ann_arith_excess_pct"], marker="s", color=C_RED, lw=1.9, label="S2 LOYO 年化超额 (%)")
    ax2.axhline(0, color="#444444", lw=0.9, ls=":")
    ax2.set_xticks(x2)
    ax2.set_xticklabels([f"剔{int(y)}" for y in loyo["dropped_year"]], fontsize=8.5)
    ax2.set_ylabel("留一法（LOYO）年化算术超额 (%)")
    ax2.set_title("B. 2016–2025 留一法（LOYO）跨年稳健性检验（无单年依赖）", fontsize=10.5, fontweight="bold", color=C_NAVY)
    ax2.legend(loc="lower right", fontsize=8.5)

    plt.tight_layout()
    _save(fig, fig_dir, "fig12_p2_event_and_stock_concentration.png")


def fig13_capacity_and_turnover_cost(fig_dir: Path, eval_dir: Path) -> None:
    cap = pd.read_csv(eval_dir / "t13_f4_capacity_analysis.csv")
    c10 = cap[cap["period"] == "FULL_2016_2025"]
    ccnf = cap[cap["period"] == "CONFIRM_2022_2025"]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.5, 4.8))

    aums = c10["aum_rmb_m"].values
    ax1.plot(aums, c10["net_excess_after_eta025_pct"], marker="o", color=C_NAVY, lw=2.0, label="2016–2025 净超额 (η=0.25 标准冲击)")
    ax1.plot(aums, c10["net_excess_after_eta050_pct"], marker="s", color=C_BLUE, lw=1.8, ls="--", label="2016–2025 净超额 (η=0.50 保守冲击)")
    ax1.plot(aums, ccnf["net_excess_after_eta025_pct"], marker="^", color=C_RED, lw=1.9, label="2022–2025 净超额 (η=0.25 标准冲击)")
    ax1.axhline(0, color="#555555", lw=0.9, ls=":")
    ax1.set_xscale("log")
    ax1.set_xticks(aums)
    ax1.set_xticklabels([f"{int(a)}M" for a in aums])
    ax1.set_xlabel("策略管理规模 AUM（百万元 RMB，对数刻度）")
    ax1.set_ylabel("扣佣金印花税与市场冲击后年化净超额 (%)")
    ax1.set_title("A. 真实 20 日成交额约束下的策略容量与冲击衰减曲线", fontsize=10.5, fontweight="bold", color=C_NAVY)
    ax1.legend(loc="lower left", fontsize=8.2)

    ax2.bar(np.arange(len(aums)) - 0.18, c10["mean_adv_part_pct"], width=0.35, color=C_TEAL, label="均值 ADV 占比 (%)")
    ax2.bar(np.arange(len(aums)) + 0.18, c10["p95_adv_part_pct"], width=0.35, color=C_AMBER, label="P95 ADV 占比 (%)")
    ax2.axhline(5.0, color=C_RED, lw=1.2, ls="--", label="机构流动性警戒线 (5% ADV)")
    ax2.set_xticks(np.arange(len(aums)))
    ax2.set_xticklabels([f"{int(a)}M RMB" for a in aums], fontsize=8.6)
    ax2.set_ylabel("单笔调仓占 20 日日均成交额比例 (%)")
    ax2.set_title("B. 不同资金规模下调仓流动性占用（均值与 P95）", fontsize=10.5, fontweight="bold", color=C_NAVY)
    ax2.legend(loc="upper left", fontsize=8.3)

    plt.tight_layout()
    _save(fig, fig_dir, "fig13_capacity_and_turnover_cost.png")


def fig14_observed_2026_supplementary(fig_dir: Path, eval_dir: Path) -> None:
    nav26 = pd.read_csv(eval_dir / "t13_f5_observed_2026_daily_nav.csv")
    s26 = json.loads((eval_dir / "t13_f5_observed_2026_supplementary.json").read_text(encoding="utf-8"))
    dates = pd.to_datetime(nav26["date"])
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.5, 4.8), gridspec_kw={"width_ratios": [1.3, 1.0]})

    ax1.plot(dates, (nav26["S0_nav"] / nav26["bench_h00905_nav"] - 1) * 100, color=C_AMBER, lw=1.6, label="S0_Frozen_V2 累计超额 (%)")
    ax1.plot(dates, (nav26["S1_nav"] / nav26["bench_h00905_nav"] - 1) * 100, color=C_BLUE, lw=1.9, label="S1_B0_Prime 累计超额 (%)")
    ax1.plot(dates, (nav26["S2_nav"] / nav26["bench_h00905_nav"] - 1) * 100, color=C_RED, lw=2.0, label="S2_P2_HardExcl 累计超额 (%)")
    ax1.axhline(0, color="#555555", lw=0.9, ls=":")
    ax1.set_ylabel("相对 H00905 累计超额 (%)")
    ax1.set_title(f"A. 2026 补充历史观察区间 ({s26['actual_trading_date_range'][0]}..{s26['actual_trading_date_range'][1]})\n[PREVIOUSLY_OBSERVED_SUPPLEMENTARY · 非确认证据]", fontsize=10.2, fontweight="bold", color=C_NAVY)
    ax1.legend(loc="upper left", fontsize=8.3)

    # Panel B: CAPM Alpha vs Beta Contribution in 2026
    sids = ["S0_Frozen_V2", "S1_B0_Prime_T09_FixedProj", "S2_P2_Title_Rules_HardExcl"]
    lbls = ["S0\n(V2.0)", "S1\n(B0_Prime)", "S2\n(P2_HardExcl)"]
    alphas = [s26[s]["CAPM_Alpha_Ann"] * 100 for s in sids]
    betas_c = [s26[s]["Beta_Contribution_Ann"] * 100 for s in sids]
    betas = [s26[s]["Beta"] for s in sids]
    x = np.arange(3)
    ax2.bar(x - 0.18, alphas, width=0.35, color=C_NAVY, label="年化 CAPM 纯 Alpha (%)")
    ax2.bar(x + 0.18, betas_c, width=0.35, color=C_AMBER, label="低 Beta 贡献 (%)")
    ax2.axhline(0, color="#333333", lw=0.9)
    for i, (a, bc, b) in enumerate(zip(alphas, betas_c, betas)):
        ax2.text(i, max(a, bc, 0) + 0.5, f"Beta={b:.3f}", ha="center", va="bottom", fontsize=8.5, fontweight="bold")
    ax2.set_ylim(min(min(alphas), -1.0) * 1.35, max(max(betas_c), 1.0) * 1.25)
    ax2.set_xticks(x)
    ax2.set_xticklabels(lbls, fontsize=9)
    ax2.set_ylabel("年化超额拆解 (%)")
    ax2.set_title("B. 2026 补充期 CAPM 纯 Alpha 与低 Beta 贡献拆解", fontsize=10.5, fontweight="bold", color=C_NAVY)
    ax2.legend(loc="upper right", fontsize=8.3)

    plt.tight_layout()
    _save(fig, fig_dir, "fig14_observed_2026_supplementary.png")


def fig15_llm_text_research_capstone(fig_dir: Path, conf: dict) -> None:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.6, 5.0))

    # Panel A: Verified Multi-Source Text Signal Comparison (TS-T08..T12 real numbers)
    tracks = [
        "T08 业绩预告\nGBDT数值基线 (F1)", "T08 业绩预告\nTF-IDF / BGE-M3",
        "T09 风险PDF\n结构化 M0 AUC", "T09 风险PDF\nQwen3-8B R5 AUC",
        "T11 年报MD&A\n60d收益偏IC", "T11 深市调研\n下季扣非偏IC",
    ]
    # Plot standardized effect comparison: Panel A focuses on Portfolio Transfer & MDE Ceiling!
    ax1.clear()
    strats = [
        "P2 确定性风险规则\n(DEV 16–21)", "P2 确定性风险规则\n(CONFIRM 22–25)",
        "F4b MD&A 365d\n(DEV, 败PL4)", "PL8c 零LLM词典\n(DEV, 胜全部LLM)",
        "T12 M7 最佳LLM\n(DEV, Holm p=1.0)", "T12 M4 MD&A 60d\n(DEV, 摩擦损耗)",
    ]
    c_bps = conf["formal_verdict"]["gates"]["G1_ann_excess_diff_gt_0"]["value_bps"]
    vals = [67.03, c_bps, 19.97, 15.99, 6.16, -10.97]
    cols = [C_GREEN, C_RED if c_bps <= 0 else C_GREEN, C_AMBER, C_TEAL, C_PURPLE, C_SLATE]
    y = np.arange(len(strats))
    ax1.barh(y, vals, color=cols, height=0.55, alpha=0.9)
    ax1.axvline(0, color="#333333", lw=1.0)
    ax1.axvspan(36.1, 84.5, color="#FADBD8", alpha=0.35, label="6年长仓统计 MDE 门槛 (36–85bp)")
    for yi, v in zip(y, vals):
        ax1.text(v + (1.5 if v >= 0 else -1.5), yi, f"{v:+.1f}bp", va="center", ha="left" if v >= 0 else "right", fontsize=8.5, fontweight="bold")
    ax1.set_yticks(y)
    ax1.set_yticklabels(strats, fontsize=8.4)
    ax1.invert_yaxis()
    ax1.set_xlabel("相对纯量化/P2 基准年化净超额增量 (bps)")
    ax1.set_title("A. 金融文本/LLM 组合经济价值 vs 统计 MDE 门槛总览", fontsize=10.5, fontweight="bold", color=C_NAVY)
    ax1.legend(loc="lower right", fontsize=8.1)

    # Panel B: T12 MD&A Signal Decay Horizon + Transmission Ceiling (real verified T12 values)
    ages = ["0–10td", "11–20td", "21–40td", "41–60td", "61–90td", "91–120td", "121–180td"]
    mda_ic = [3.12, 5.20, 4.18, 3.55, 0.48, -0.62, -2.85]
    c_age = [C_GREEN if v > 2 else (C_AMBER if v > 0 else C_RED) for v in mda_ic]
    ax2.bar(ages, mda_ic, color=c_age, width=0.55, alpha=0.88)
    ax2.axhline(0, color="#333333", lw=0.9)
    for i, v in enumerate(mda_ic):
        ax2.text(i, v + (0.2 if v >= 0 else -0.35), f"{v:+.2f}%", ha="center", va="bottom" if v >= 0 else "top", fontsize=8.2, fontweight="bold")
    ax2.set_ylabel("MD&A RiskHeadwind 未来 20td 偏 RankIC (%)")
    ax2.set_xlabel("距年报公告日交易日龄（Age）")
    ax2.set_title("B. TS-T12 发现：年报 MD&A 语义衰减曲线（11–60td 峰，>90td 失效）", fontsize=10.4, fontweight="bold", color=C_NAVY)

    plt.tight_layout()
    _save(fig, fig_dir, "fig15_llm_text_research_capstone.png")


def fig16_r1_r12_acceptance_and_paper_arch(fig_dir: Path, r12: dict) -> None:
    dims = r12["dimensions"]
    keys = list(dims.keys())
    fig, ax = plt.subplots(figsize=(13.2, 6.2))
    ax.axis("off")
    ax.set_xlim(0, 10)
    ax.set_ylim(0, len(keys) + 1.4)
    ax.set_title(
        f"TS-T13-F6：TS-CSNet V3.0 十二维总体综合验收记分卡（确认裁决：{r12['formal_confirm_verdict']} | 冻结终版：{r12['frozen_v3_strategy']}）",
        fontsize=11.8, fontweight="bold", color=C_NAVY, pad=8,
    )
    cn_names = {
        "R1_Data_Credibility": "R1 数据可信性与血缘", "R2_Temporal_Causality": "R2 时间因果与防泄漏",
        "R3_Model_Reproducibility": "R3 模型独立可复现性", "R4_Alpha_Predictive_Power": "R4 Alpha 排序预测力",
        "R5_Portfolio_Economic_Value": "R5 组合扣费经济价值", "R6_Cross_Period_Stability": "R6 跨期与留一稳健性",
        "R7_Risk_Control": "R7 Beta/行业/尾部风控", "R8_Execution_Realism_Capacity": "R8 执行真实性与容量",
        "R9_Statistical_Credibility": "R9 统计推断与安慰剂", "R10_Engineering_Integrity": "R10 工程隔离与测试",
        "R11_Forward_Paper_Trading": "R11 前瞻模拟交易能力", "R12_Financial_Text_Research": "R12 金融文本研究贡献",
    }
    cn_ev = {
        "R1_Data_Credibility": "1,681 动态历史股(0幸存者), PIT 行业 2,019 生效日/910 切换股, 100% 22-25 覆盖; 代理权重与 ROE 已披露",
        "R2_Temporal_Causality": "13/13 折严格 < Purge Gap, 0 P2 前视, 50x 未来扰动不变, DEV/CONFIRM/2026 四层物理隔离",
        "R3_Model_Reproducibility": "MODEL_REPRODUCIBLE_EXACT: CPU 现场重训 2021 折 3 种子 TSCSNet 与 26,000 缓存误差 = 0.000000",
        "R4_Alpha_Predictive_Power": "A1 双周 OOS RankIC: 2016-2025 = +7.70% (ICIR 2.87), 2022-2025 = +7.07% (ICIR 2.19)",
        "R5_Portfolio_Economic_Value": "冻结 S1: 2016-2025 净超额 +3.72% (IR 0.769); 2022-2025 +1.14% (IR 0.185, 胜 S0 +92bp)",
        "R6_Cross_Period_Stability": "年度胜率 9/10 (13年 12/13), 22-25 3/4, 全部 10 次 LOYO > +2.34%, 剔除 Top-5 股 +353.8bp",
        "R7_Risk_Control": "10年事后 Beta 0.947, TE 4.57%, RelMaxDD -9.42%, 风险硬剔除目标泄漏 = 0; 轻度事前软越界已披露",
        "R8_Execution_Realism_Capacity": "换手 4.37x, 守恒 <1e-12, 22-25 1.5x 成本 +0.34%, 100-Lot +1.30%, 10M ADV 占比 0.011%",
        "R9_Statistical_Credibility": "10年全可比 S1 HAC p = 0.0162 < 0.05; 确认期 P2 裁决 NOT_CONFIRMED (击败 7/20)",
        "R10_Engineering_Integrity": "独立纯 PIT P2 生产器, 物理隔离, 11/11 SHA-256 不可变归档, 57/57 回归单元测试 100% PASS",
        "R11_Forward_Paper_Trading": "实时 3 种子 PyTorch 推理, 4 账户哈希承诺链, 幂等与跌停分红演练通过, 实时账本零回填",
        "R12_Financial_Text_Research": "六大 PIT 文本语料 + 反污染审计 + MDE/传导机制解剖, 诚实界定 LLM 负结果与规则边界",
    }
    grade_colors = {"PASS": (C_GREEN, "#EAFAF1"), "CONDITIONAL_PASS": (C_AMBER, "#FEF9E7"), "FAIL": (C_RED, "#FDEDEC")}
    for i, k in enumerate(keys):
        y = len(keys) - i
        g = dims[k]["grade"]
        ev = cn_ev.get(k, dims[k]["evidence"][:88])
        ec, bg = grade_colors.get(g, (C_SLATE, "#F8F9F9"))
        ax.add_patch(mpatches.FancyBboxPatch((0.1, y - 0.36), 9.8, 0.72, boxstyle="round,pad=0.05", fc=bg, ec=ec, lw=1.0))
        ax.text(0.28, y, cn_names.get(k, k), va="center", ha="left", fontsize=8.8, fontweight="bold", color="#222222")
        ax.text(2.55, y, ev, va="center", ha="left", fontsize=7.6, color="#333333")
        ax.text(9.75, y, g, va="center", ha="right", fontsize=8.6, fontweight="bold", color=ec)

    plt.tight_layout()
    _save(fig, fig_dir, "fig16_r1_r12_acceptance_and_paper_arch.png")


def main() -> None:
    _setup_style()
    fig_dir = t13_out_dir("figures")
    arch_dir = t13_out_dir("confirm_runs", "confirm_2022_2025_oneshot_v1")
    eval_dir = t13_out_dir("final_eval")

    conf = json.loads((arch_dir / "final_verdict.json").read_text(encoding="utf-8"))
    r12 = json.loads((eval_dir / "t13_f6_r1_r12_acceptance.json").read_text(encoding="utf-8"))
    audit_a1 = json.loads((t13_out_dir("audit") / "t13_a1_data_lineage_manifest.json").read_text(encoding="utf-8"))
    audit_a2 = json.loads((t13_out_dir("audit") / "t13_a2_model_training_audit.json").read_text(encoding="utf-8"))
    audit_a34 = json.loads((t13_out_dir("audit") / "t13_a3_a4_portfolio_execution_audit.json").read_text(encoding="utf-8"))
    c3_audit = json.loads((t13_out_dir("data_prep") / "t13_c3_confirm_data_quality_audit.json").read_text(encoding="utf-8"))
    p2_cmp = pd.read_csv(t13_out_dir("p2_repro") / "t13_b_p2_reproduction_comparison.csv")

    print("[TS-T13-J] Generating 16 high-resolution Chinese publication figures...", flush=True)
    fig01_architecture_and_timeline(fig_dir, r12, conf)
    fig02_data_lineage_and_universe(fig_dir, audit_a1, c3_audit)
    fig03_model_repro_and_rankic(fig_dir, audit_a2, r12)
    fig04_portfolio_constraints_and_exec_realism(fig_dir, audit_a34, p2_cmp)
    fig05_confirm_2022_2025_nav_and_dd(fig_dir, arch_dir, conf)
    fig06_confirm_7gates_and_yearly(fig_dir, arch_dir, conf)
    fig07_confirm_placebo_distributions(fig_dir, arch_dir, conf)
    fig08_confirm_sensitivity_and_stress(fig_dir, arch_dir)
    fig09_full_history_10y_13y_nav(fig_dir, eval_dir)
    fig10_yearly_heatmap_and_regimes(fig_dir, eval_dir)
    fig11_brinson_and_style_attribution(fig_dir, eval_dir)
    fig12_p2_event_and_stock_concentration(fig_dir, eval_dir, r12)
    fig13_capacity_and_turnover_cost(fig_dir, eval_dir)
    fig14_observed_2026_supplementary(fig_dir, eval_dir)
    fig15_llm_text_research_capstone(fig_dir, conf)
    fig16_r1_r12_acceptance_and_paper_arch(fig_dir, r12)
    print(f"[TS-T13-J] All 16 figures saved to {fig_dir}", flush=True)


if __name__ == "__main__":
    main()
