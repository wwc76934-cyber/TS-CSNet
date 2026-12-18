"""Generate clean, high-DPI, v4.pptx-matched charts for Part 4 of the Final Presentation Deck.

Palette matches TS-CSNet_中期汇报_v4.pptx exactly:
  - Navy:     #1B365D / #14233A
  - Crimson:  #9B1B30
  - Steel:    #6F8BAE
  - Green:    #1B6B4F
  - Gold:     #B47B28
  - Ink:      #1A2230
  - Muted:    #6B7684
  - Grid:     #E3DFD6

Outputs: figures/slides_final/f01..f05.png
"""

from __future__ import annotations

from pathlib import Path
import matplotlib

matplotlib.use("Agg")
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
OUT_DIR = PROJECT_ROOT / "figures" / "slides_final"
OUT_DIR.mkdir(parents=True, exist_ok=True)

NAVY = "#1B365D"
NAVY_DARK = "#14233A"
CRIMSON = "#9B1B30"
STEEL = "#6F8BAE"
GREEN = "#1B6B4F"
GOLD = "#B47B28"
LIGHT = "#B9C3D1"
INK = "#1A2230"
MUTED = "#6B7684"
GRID = "#E3DFD6"
SHADE = "#F8ECEE"

plt.rcParams.update(
    {
        "font.sans-serif": ["Microsoft YaHei", "SimHei", "DejaVu Sans"],
        "axes.unicode_minus": False,
        "font.size": 10.5,
        "axes.edgecolor": "#CFC9BD",
        "axes.linewidth": 0.8,
        "axes.labelcolor": MUTED,
        "axes.labelsize": 10.5,
        "xtick.color": MUTED,
        "ytick.color": MUTED,
        "xtick.labelsize": 9.8,
        "ytick.labelsize": 9.8,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "legend.frameon": False,
        "legend.fontsize": 9.8,
    }
)
DPI = 260


def save(fig: plt.Figure, name: str) -> None:
    fig.savefig(OUT_DIR / name, dpi=DPI, bbox_inches="tight", pad_inches=0.06, facecolor="white")
    plt.close(fig)


def make_f01_paper_nav_excess() -> None:
    """Slide 26: 17-day V1.0 paper trading NAV vs H00905 + cumulative excess bar/line."""
    nav = pd.read_csv(PROJECT_ROOT / "outputs" / "paper_trading" / "v1" / "daily_nav.csv")
    # Prepend anchor 2026-11-24 = 1.0000 for visual continuity
    dates = ["11-24"] + [d[5:] for d in nav["date"].tolist()]
    s_nav = [1.0] + nav["nav"].tolist()
    b_nav = [1.0] + nav["bench_h00905_nav"].tolist()
    exc_pct = [0.0] + (nav["cumulative_excess"] * 100.0).tolist()
    x = np.arange(len(dates))
    rebal_x = dates.index("12-09")

    fig, (ax1, ax2) = plt.subplots(
        2, 1, figsize=(7.35, 3.55), sharex=True, gridspec_kw={"height_ratios": [1.65, 1.0], "hspace": 0.14}
    )

    ax1.plot(x, s_nav, color=CRIMSON, lw=2.4, marker="o", ms=3.8, label="V1.0 模拟组合净值 (期末 1.0848)")
    ax1.plot(x, b_nav, color=STEEL, lw=2.0, ls="--", marker="s", ms=3.2, label="H00905 全收益基准 (期末 1.0701)")
    ax1.axvline(rebal_x, color=NAVY, lw=1.1, ls=":", alpha=0.85)
    ax1.text(
        rebal_x + 0.25,
        0.992,
        "12-09 首次双周调仓\n373 笔 100% 成交",
        fontsize=8.5,
        color=NAVY,
        fontweight="bold",
        va="center",
        bbox=dict(boxstyle="round,pad=0.25", facecolor="#F7F5F0", edgecolor="#CFC9BD", lw=0.7),
    )
    ax1.annotate(
        "+8.48%",
        xy=(x[-1], s_nav[-1]),
        xytext=(x[-1] - 1.7, s_nav[-1] + 0.018),
        fontsize=9.2,
        fontweight="bold",
        color=CRIMSON,
    )
    ax1.annotate(
        "+7.01%",
        xy=(x[-1], b_nav[-1]),
        xytext=(x[-1] - 1.7, b_nav[-1] - 0.028),
        fontsize=8.8,
        fontweight="bold",
        color=STEEL,
    )
    ax1.set_ylim(0.94, 1.135)
    ax1.set_ylabel("累计净值")
    ax1.grid(axis="y", color=GRID, lw=0.75)
    ax1.legend(loc="lower left", bbox_to_anchor=(0.0, 1.01), ncol=2, fontsize=9.0, handlelength=2.2)

    bars = ax2.bar(x[1:], exc_pct[1:], width=0.58, color=NAVY, alpha=0.82)
    peak_i = int(np.argmax(exc_pct[1:]))
    bars[peak_i].set_color(CRIMSON)
    ax2.axhline(0.0, color="#94A3B8", lw=0.9)
    ax2.axvline(rebal_x, color=NAVY, lw=1.1, ls=":", alpha=0.85)
    ax2.text(
        x[peak_i + 1],
        exc_pct[peak_i + 1] + 0.14,
        f"峰值 +{exc_pct[peak_i + 1]:.2f}%",
        ha="center",
        va="bottom",
        fontsize=8.4,
        color=CRIMSON,
        fontweight="bold",
    )
    ax2.text(
        x[-1],
        exc_pct[-1] + 0.14,
        f"+{exc_pct[-1]:.2f}%",
        ha="center",
        va="bottom",
        fontsize=8.6,
        color=NAVY,
        fontweight="bold",
    )
    ax2.set_ylim(0.0, 2.95)
    ax2.set_ylabel("累计超额 (%)")
    ax2.grid(axis="y", color=GRID, lw=0.75)
    ax2.set_xticks(x[::2])
    ax2.set_xticklabels([dates[i] for i in x[::2]], fontsize=8.8)

    save(fig, "f01_paper_nav_excess.png")


def make_f02_paper_attribution_checks() -> None:
    """Slide 27: Top PnL contributors (top) + Group return comparison answering 3 midterm checks (bottom)."""
    pt = PROJECT_ROOT / "outputs" / "paper_trading" / "v1"
    pos = pd.read_csv(pt / "positions.csv")
    trades = pd.read_csv(pt / "trades.csv")
    sigs = pd.read_csv(pt / "signals.csv")

    rpnl = trades.groupby("code")["realized_pnl"].sum()
    fees = trades.groupby("code")["fee"].sum()
    name_map = dict(zip(sigs["code"], sigs["name"]))
    ind_map = dict(zip(sigs["code"], sigs["industry"]))
    pos_idx = pos.set_index("code")

    rows = []
    for c in sorted(set(pos["code"]) | set(trades["code"])):
        upnl = float(pos_idx.loc[c, "unrealized_pnl"]) if c in pos_idx.index else 0.0
        r = float(rpnl.get(c, 0.0))
        f = float(fees.get(c, 0.0))
        rows.append({"code": c, "name": name_map.get(c, c), "ind": ind_map.get(c, ""), "net_pnl": (upnl + r - f) / 1e4})
    pnl_df = pd.DataFrame(rows).sort_values("net_pnl", ascending=False)
    top8 = pnl_df.head(8).iloc[::-1]

    # Bottom panel: 11-25 open -> 12-17 close return across key groups
    labels = [
        "11-24 前15大重仓\n(等权均值)",
        "模拟组合实际\n(扣费含分红)",
        "78只未配股\n(算术均值)",
        "H00905 全收益\n(业绩基准)",
        "422只持仓股\n(等权均值)",
        "78只未配股\n(中位数)",
    ]
    vals = [18.38, 8.48, 9.27, 7.01, 6.60, 5.79]
    cols = [CRIMSON, NAVY, GOLD, STEEL, "#4A7C59", LIGHT]

    fig, (ax1, ax2) = plt.subplots(
        2, 1, figsize=(7.25, 4.70), gridspec_kw={"height_ratios": [1.18, 1.0], "hspace": 0.52}
    )

    y1 = np.arange(len(top8))
    bar_cols = [CRIMSON if ind in ("电子", "通信") else NAVY for ind in top8["ind"]]
    ax1.barh(y1, top8["net_pnl"], height=0.64, color=bar_cols, alpha=0.9)
    ax1.set_yticks(y1)
    ax1.set_yticklabels([f"{n} ({i})" for n, i in zip(top8["name"], top8["ind"])], fontsize=9.2, color=INK)
    for yi, v in zip(y1, top8["net_pnl"]):
        ax1.text(v + 0.12, yi, f"+{v:.2f}万", va="center", ha="left", fontsize=8.8, fontweight="bold", color=INK)
    ax1.set_xlim(0, 7.6)
    ax1.set_xlabel("17 日净盈亏贡献（万元，红色为电子/通信科技主线）", fontsize=9.6)
    ax1.set_title("① 前 8 大个股净盈亏贡献（合计 +24.28 万元）", loc="left", fontsize=10.5, fontweight="bold", color=NAVY, pad=6)
    ax1.grid(axis="x", color=GRID, lw=0.75)

    x2 = np.arange(len(labels))
    ax2.bar(x2, vals, width=0.56, color=cols, alpha=0.92)
    for xi, v in zip(x2, vals):
        ax2.text(xi, v + 0.45, f"+{v:.2f}%", ha="center", va="bottom", fontsize=8.8, fontweight="bold", color=INK)
    ax2.set_xticks(x2)
    ax2.set_xticklabels(labels, fontsize=8.4, color=INK)
    ax2.set_ylim(0, 21.8)
    ax2.set_ylabel("区间收益 (%)")
    ax2.set_title("② 11-25 开盘至 12-17 收盘：头部重仓 vs 基准 vs 78 只未配股", loc="left", fontsize=10.5, fontweight="bold", color=NAVY, pad=6)
    ax2.grid(axis="y", color=GRID, lw=0.75)

    save(fig, "f02_paper_attribution_checks.png")


def make_f03_v2_iteration_progression() -> None:
    """Slide 28: Iteration progression from V0 -> V1.0 (9y) -> B-Clean (9y) -> B-Ext (13y) -> P2 -> V2.0 Final."""
    stages = [
        "V0 早期\nTop50 等权\n(9y)",
        "V1.0 中期\nB-Legacy\n(9y)",
        "TS-T02\nB-Clean\n(9y 审计)",
        "TS-T03\nB-Ext P0\n(13y)",
        "TS-T04\n行业内 P2\n(13y)",
        "V2.0 最终\n残差+高凸\n(13y)",
    ]
    irs = [0.09, 0.19, 0.202, 0.599, 0.833, 1.061]
    reldd = [22.94, 14.62, 14.48, 14.90, 11.04, 10.48]
    betas = [0.85, 0.84, 0.85, 0.91, 0.94, 0.96]

    x = np.arange(len(stages))
    fig, ax1 = plt.subplots(figsize=(7.25, 3.55))

    bar_colors = [LIGHT, STEEL, STEEL, NAVY, "#4A6F94", CRIMSON]
    ax1.bar(x - 0.16, irs, width=0.34, color=bar_colors, label="投资组合信息比率 IR（左轴）")
    for xi, v in zip(x - 0.16, irs):
        ax1.text(xi, v + 0.03, f"{v:.2f}", ha="center", va="bottom", fontsize=9.0, fontweight="bold", color=INK)
    ax1.set_ylim(0, 1.28)
    ax1.set_ylabel("信息比率 IR", color=NAVY)
    ax1.grid(axis="y", color=GRID, lw=0.75)

    ax2 = ax1.twinx()
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_color("#CFC9BD")
    ax2.plot(x + 0.16, reldd, color=GOLD, lw=2.2, marker="D", ms=5.3, label="相对最大回撤幅度 %（右轴，越低越好）")
    for xi, v in zip(x + 0.16, reldd):
        ax2.text(xi + 0.04, v + 1.05, f"-{v:.1f}%", ha="center", va="bottom", fontsize=8.1, color="#8C5D18", fontweight="bold")
    ax2.set_ylim(0, 29.5)
    ax2.set_ylabel("相对最大回撤幅度 (%)", color="#8C5D18")

    ax1.set_xticks(x)
    ax1.set_xticklabels([f"{s}\nβ={b:.2f}" for s, b in zip(stages, betas)], fontsize=8.0, color=INK)

    h1, l1 = ax1.get_legend_handles_labels()
    h2, l2 = ax2.get_legend_handles_labels()
    ax1.legend(h1 + h2, l1 + l2, loc="lower left", bbox_to_anchor=(0.0, 1.01), ncol=2, fontsize=8.5)

    save(fig, "f03_v2_iteration_progression.png")


def make_f04_v2_portfolio_brinson() -> None:
    """Slide 29: Controlled V2 ablation (P0 -> P2 -> A1_P2 -> BarraQP -> V2 Final) + 13y Brinson."""
    labels = [
        "P0 原始\nSoft-Tilt",
        "P2 行业内\n标准化",
        "第一刀 1A\n残差标签 P2",
        "P4b 硬Beta\n[0.92,1.08]",
        "Barra 因子\n结构化 QP",
        "V2.0 最终\n残差+高凸",
    ]
    dev_ir = [1.051, 1.348, 1.471, 0.675, 1.160, 1.639]
    full_ir = [0.599, 0.833, 0.923, 0.596, 0.827, 1.061]

    fig, (ax1, ax2) = plt.subplots(
        2, 1, figsize=(7.25, 4.70), gridspec_kw={"height_ratios": [1.15, 1.0], "hspace": 0.48}
    )

    x = np.arange(len(labels))
    w = 0.34
    b1 = ax1.bar(x - w / 2, dev_ir, width=w, color=NAVY, alpha=0.92, label="预注册 DEV (2013–2021) IR [选型依据]")
    b2 = ax1.bar(x + w / 2, full_ir, width=w, color=STEEL, alpha=0.88, label="全周期 13 年 (2013–2025) IR")
    b1[-1].set_color(CRIMSON)
    b2[-1].set_color("#C95D6F")

    for xi, v in zip(x - w / 2, dev_ir):
        ax1.text(xi, v + 0.035, f"{v:.2f}", ha="center", va="bottom", fontsize=8.3, fontweight="bold", color=INK)
    for xi, v in zip(x + w / 2, full_ir):
        ax1.text(xi, v + 0.035, f"{v:.2f}", ha="center", va="bottom", fontsize=8.3, color=MUTED)

    ax1.set_xticks(x)
    ax1.set_xticklabels(labels, fontsize=8.2, color=INK)
    ax1.set_ylim(0, 2.08)
    ax1.set_ylabel("信息比率 IR")
    ax1.set_title("① V2.0 双刀升级受控消融（严守 DEV 选型：残差+高凸全面领跑）", loc="left", fontsize=10.1, fontweight="bold", color=NAVY, pad=6)
    ax1.grid(axis="y", color=GRID, lw=0.75)
    ax1.legend(loc="upper left", ncol=2, fontsize=8.0)

    # Bottom: 13y Brinson-Fachler comparison P0 vs V2_Final_Orth35_Exp
    cats = ["行业内选股\n(Selection)", "行业配置\n(Allocation)", "交互效应\n(Interaction)", "合计毛主动超额\n(Gross Active)"]
    p0_vals = [4.13, 0.50, -0.75, 3.89]
    v2_vals = [6.80, -0.17, -0.25, 6.37]
    x2 = np.arange(len(cats))
    ax2.bar(x2 - w / 2, p0_vals, width=w, color=STEEL, label="P0 原始 Soft-Tilt（电子拖累 -33.0bp/年）")
    ax2.bar(x2 + w / 2, v2_vals, width=w, color=CRIMSON, label="V2.0 最终版（电子翻正 +2.8bp/年，选股 +6.80%）")
    ax2.axhline(0, color="#94A3B8", lw=0.9)
    for xi, v in zip(x2 - w / 2, p0_vals):
        off = 0.16 if v >= 0 else -0.22
        ax2.text(xi, v + off, f"{v:+.2f}%", ha="center", va="bottom" if v >= 0 else "top", fontsize=8.3, color=INK)
    for xi, v in zip(x2 + w / 2, v2_vals):
        off = 0.16 if v >= 0 else -0.22
        ax2.text(xi, v + off, f"{v:+.2f}%", ha="center", va="bottom" if v >= 0 else "top", fontsize=8.3, fontweight="bold", color=CRIMSON)
    ax2.set_xticks(x2)
    ax2.set_xticklabels(cats, fontsize=8.6, color=INK)
    ax2.set_ylim(-1.9, 8.25)
    ax2.set_ylabel("年化贡献 (%)")
    ax2.set_title("② 13 年 Brinson-Fachler 归因：行业内选股跃升 +65%，电子由负翻正", loc="left", fontsize=10.1, fontweight="bold", color=NAVY, pad=6)
    ax2.grid(axis="y", color=GRID, lw=0.75)
    ax2.legend(loc="upper center", fontsize=8.1, ncol=1)

    save(fig, "f04_v2_portfolio_brinson.png")


def make_f05_v2_13y_regimes_holdout() -> None:
    """Slide 30: Left = 13y relative excess NAV (P0 vs P2 vs V2 Final); Right = 5 regimes + 2026 Holdout IR."""
    df = pd.read_csv(PROJECT_ROOT / "outputs" / "v2_research" / "t04b_v2_upgrade" / "v2_final_daily_nav_13y.csv")
    df["date"] = pd.to_datetime(df["date"])
    rel_p0 = df["P0_Excess_NAV"]
    rel_p2 = df["V2_Prev_A0_P2_Excess_NAV"]
    rel_v2 = df["V2_Final_Orth35_Excess_NAV"]

    reg = pd.read_csv(PROJECT_ROOT / "outputs" / "v2_research" / "t04b_v2_upgrade" / "v2_final_regimes.csv")
    reg_order = [
        ("Bull_Mkt", "上涨市\n(Bull)"),
        ("Bear_Mkt", "下跌市\n(Bear)"),
        ("Sideways", "震荡市\n(Sideways)"),
        ("HighVol", "高波动\n(HighVol)"),
        ("LowVol", "低波动\n(LowVol)"),
    ]
    p0_reg, v2_reg = [], []
    for k, _ in reg_order:
        r0 = reg[(reg["Regime"].str.startswith(k)) & (reg["Model"] == "P0_OrigSoftTilt")]["IR"].iloc[0]
        r2 = reg[(reg["Regime"].str.startswith(k)) & (reg["Model"] == "V2_Final_Orth35_Exp")]["IR"].iloc[0]
        p0_reg.append(float(r0))
        v2_reg.append(float(r2))
    r_labels = [lbl for _, lbl in reg_order] + ["2026留出\n(未接触)"]
    p0_reg.append(0.74)
    v2_reg.append(0.75)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.10, 3.60), gridspec_kw={"width_ratios": [1.32, 1.0], "wspace": 0.22})

    ax1.axvspan(pd.Timestamp("2022-01-01"), pd.Timestamp("2025-12-31"), color="#F3EFE6", zorder=0)
    ax1.axvspan(pd.Timestamp("2025-01-01"), pd.Timestamp("2025-12-31"), color=SHADE, zorder=0)
    ax1.axvline(pd.Timestamp("2022-01-01"), color="#94A3B8", lw=1.0, ls="--")
    ax1.axhline(1.0, color="#94A3B8", lw=0.85, ls=":")
    ax1.plot(df["date"], rel_p0, color=LIGHT, lw=1.6, label="P0 原始 Soft-Tilt (IR 0.60, 超额 +3.59%)")
    ax1.plot(df["date"], rel_p2, color=STEEL, lw=1.75, ls="--", label="行业内 P2 中间版 (IR 0.83, 超额 +3.54%)")
    ax1.plot(df["date"], rel_v2, color=CRIMSON, lw=2.3, label="V2.0 最终版 (IR 1.06, 超额 +5.00%, 12/13年胜)")
    ax1.text(pd.Timestamp("2017-02-01"), 2.02, "DEV 选型期 (2013–2021)\nV2.0 IR 1.64 · 超额 +7.20%", ha="center", fontsize=8.5, color=NAVY, fontweight="bold")
    ax1.text(pd.Timestamp("2023-07-01"), 1.32, "CONFIRM\n(2022–2024)", ha="center", fontsize=8.1, color=MUTED, fontweight="bold")
    ax1.text(pd.Timestamp("2025-07-01"), 1.32, "2025 急涨\n亏损腰斩\n-4.99%", ha="center", fontsize=8.1, color=CRIMSON, fontweight="bold")
    ax1.set_ylim(0.95, 2.22)
    ax1.set_ylabel("相对 H00905 累计净值")
    ax1.xaxis.set_major_locator(mdates.YearLocator(2))
    ax1.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
    ax1.grid(axis="y", color=GRID, lw=0.75)
    ax1.set_title("① 13 年（2013–2025）相对基准净值：残差标签+高凸性实现双跃升", loc="left", fontsize=10.1, fontweight="bold", color=NAVY, pad=6)
    ax1.legend(loc="lower right", fontsize=8.0)

    x = np.arange(len(r_labels))
    w = 0.35
    ax2.bar(x - w / 2, p0_reg, width=w, color=STEEL, label="P0 原始 Soft-Tilt")
    bars2 = ax2.bar(x + w / 2, v2_reg, width=w, color=CRIMSON, label="V2.0 最终版")
    bars2[-1].set_color(GREEN)
    for xi, v in zip(x - w / 2, p0_reg):
        ax2.text(xi, v + 0.03, f"{v:.2f}", ha="center", va="bottom", fontsize=7.9, color=MUTED)
    for xi, v in zip(x + w / 2, v2_reg):
        ax2.text(xi, v + 0.03, f"{v:.2f}", ha="center", va="bottom", fontsize=8.1, fontweight="bold", color=INK)
    ax2.axvline(4.5, color="#94A3B8", lw=1.0, ls=":")
    ax2.set_xticks(x)
    ax2.set_xticklabels(r_labels, fontsize=8.3, color=INK)
    ax2.set_ylim(0, 1.76)
    ax2.set_ylabel("信息比率 IR")
    ax2.set_title("② 5 类事前市场状态（5/5 全面占优）与 2026 留出期", loc="left", fontsize=10.1, fontweight="bold", color=NAVY, pad=6)
    ax2.grid(axis="y", color=GRID, lw=0.75)
    ax2.legend(loc="upper left", fontsize=8.4)

    save(fig, "f05_v2_13y_regimes_holdout.png")


if __name__ == "__main__":
    make_f01_paper_nav_excess()
    make_f02_paper_attribution_checks()
    make_f03_v2_iteration_progression()
    make_f04_v2_portfolio_brinson()
    make_f05_v2_13y_regimes_holdout()
    print("Generated 5 final slide charts in:", OUT_DIR)
