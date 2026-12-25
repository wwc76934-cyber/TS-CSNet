# TS-CSNet V3.0 — TS-T07-C：组合换手来源拆解、交易价值分析与交易成本优化报告

> **对应任务**：`TS-T07-C`（C1–C5）  
> **预注册编号**：`T07-R1-TURNOVER`（冻结于 [preregistration_v1.json](file:///C:/Users/18137/.gemini/antigravity/worktrees/tscs-alpha/ts_t07_baseline_and/outputs/v3_research/t07/baseline/preregistration_v1.json)）  
> **核心实现**：[turnover_opt.py](file:///C:/Users/18137/.gemini/antigravity/worktrees/tscs-alpha/ts_t07_baseline_and/tscs_alpha/v3/portfolio/turnover_opt.py)、[constraints.py](file:///C:/Users/18137/.gemini/antigravity/worktrees/tscs-alpha/ts_t07_baseline_and/tscs_alpha/v3/portfolio/constraints.py)、[v3_t07_04_turnover_optimization.py](file:///C:/Users/18137/.gemini/antigravity/worktrees/tscs-alpha/ts_t07_baseline_and/scripts/v3_t07_04_turnover_optimization.py)  
> **机器可读产物**：[c2_trade_value_by_bucket.csv](file:///C:/Users/18137/.gemini/antigravity/worktrees/tscs-alpha/ts_t07_baseline_and/outputs/v3_research/t07/turnover/c2_trade_value_by_bucket.csv)、[c2_trade_value_by_signal_zone.csv](file:///C:/Users/18137/.gemini/antigravity/worktrees/tscs-alpha/ts_t07_baseline_and/outputs/v3_research/t07/turnover/c2_trade_value_by_signal_zone.csv)、[c3_turnover_optimization_summary.csv](file:///C:/Users/18137/.gemini/antigravity/worktrees/tscs-alpha/ts_t07_baseline_and/outputs/v3_research/t07/turnover/c3_turnover_optimization_summary.csv)、[c5_cost_stress_matrix.csv](file:///C:/Users/18137/.gemini/antigravity/worktrees/tscs-alpha/ts_t07_baseline_and/outputs/v3_research/t07/turnover/c5_cost_stress_matrix.csv)、[c5_neighbor_stability_grid.csv](file:///C:/Users/18137/.gemini/antigravity/worktrees/tscs-alpha/ts_t07_baseline_and/outputs/v3_research/t07/turnover/c5_neighbor_stability_grid.csv)

---

## 1. 核心结论摘要（Executive Summary）

在严格冻结 V2.0 A1 残差标签神经网络历史打分（C1，不重新训练模型）的条件下，我们系统拆解了原冻结基线（`B0_Frozen_V2`，年化单边换手 DEV `6.66x` / REUSED `6.09x` / Full `6.48x`）的每一笔真实交易价值，并对 6 大类组合效率优化方法进行了严格受控消融与成本压力测试：

1. **换手根因定位（C2）**：原策略高换手并非源于成分股调样（仅占 `1.62%`）或价格漂移再平衡（仅占 `3.62%`），而是源于**三类结构性摩擦**：
   - 原始预测打分的双周秩自相关仅 `0.5223`（EMA 0.50 后为 `0.8294`），引发高频权重微调（`<15bp` 与 `15–40bp` 调仓合计占 `34.0%` 换手）；
   - **50% 尾部硬清零边界抖动**（`exit_boundary_50pct` + `entry_boundary_50pct` 合计占 DEV `28.0%`、REUSED `34.2%` 换手）；
   - 指数倾斜（`exp(1.5z)`）放大了中性偏上信号的权重波动（线性倾斜可降换手 `-2.49x`，但会损失 `37.5%` 毛超额）。
2. **明确识别出负价值交易桶（C2）**：
   - **`exit_boundary_50pct`（50% 清零边界反复卖出）**：占 DEV `14.06%` 换手，DEV 净收益 **`-6.54 bp/yr`（`-6.89 bp/1x TO`）**，REUSED 2022–2025 净收益更恶化至 **`-38.82 bp/yr`（`-41.42 bp/1x TO`）**；
   - **`resize_large_ge40bp`（持仓大幅调仓 ≥40bp）**：DEV 净收益 **`-10.63 bp/yr`**，REUSED 净收益 **`-29.87 bp/yr`**；
   - **`resize_tiny_lt15bp`（33,673 笔均幅仅 4.9bp 的微小调仓）**：DEV 净贡献仅 `+9.65 bp/yr`，在 2022–2025 变为 **`-27.57 bp/yr`**（毛收益仅 `+1.18 bp`，成本高达 `28.75 bp`）；
   - **真正高价值交易**：深度负面清仓（`exit_deep_signal`, $z < -0.5$）在 DEV（`+25.19 bp/yr`, `+28.33 bp/1x TO`）和 REUSED（`+44.04 bp/yr`, `+50.09 bp/1x TO`）均为最稳健的净正收益来源。
3. **单因素消融发现（C3）**：
   - **最优无损单机制 — 秩滞回（`C3_Hyst_35_65`）**：仅用 35%/65% 买入卖出滞回替代 50% 硬清零，DEV 年化净超额反而由 `7.19%` 升至 **`7.37%`**，DEV IR 由 `1.635` 升至 **`1.643`**（毛收益保留率 **`99.4%`**），DEV 换手由 `6.66x` 降至 `5.92x`，REUSED IR 由 `-0.055` 翻正至 **`+0.014`**（Full IR `1.088` vs `1.058`）。
   - **固定绝对免交易区间（25bp/50bp）失效**：在中证 500 均权仅 ~20bp 的组合中，固定 25bp/50bp 阈值冻结了大量有效调仓，DEV 毛收益保留率暴跌至 `37.9%` / `22.4%`；而**相对免交易区间（`C4_NTR_Rel20pct`）**以 `4.93x` 换手保留了 `86.9%` 毛收益（DEV IR `1.593`）。
   - **预注册 DEV 达标优选组合 — `C_Combo_1_EMA030_Hyst35_65`**：严格满足预注册标准（DEV 换手 `4.21x <= 4.5x` 降幅 `-36.7%`、毛收益保留 `86.5% >= 85%`），30bp 单边高费率压力下 DEV IR（`1.182`）和全期 IR（`0.704`）均显著超越 `B0_Clean`（`1.137` / `0.595`）；深度降换手版本 `C_Combo_2_EMA030_Hyst35_65_RelNTR20` 将换手进一步压缩 `-56.1%` 至 `2.92x`（REUSED `2.48x`），2022–2025 成本侵蚀由 `1.70%/yr` 降至 `0.70%/yr`，REUSED IR 升至 `+0.126`（`+1.05%` 净超额），30bp 压力全期 IR 达 **`0.750`**（`+0.155` vs `B0_Clean`）。
   - **Barra-QP（`C5`）与边际净收益门控（`C6`）的客观审视**：`C5_BarraQP_lam3_kap003`（`REUSED_IR=+0.331`, `DEV_TO=3.61x`）与 `C6_MarginalNetBenefit_Gate`（`REUSED_IR=+0.358`, `DEV_Net=9.23%`）虽然在 2022–2025 表现亮眼，但均以大幅提高集中度（持仓降至 `91–116` 只、Active Share `80%–81%`、Top10 权重 `22%–27%`）和扩大跟踪误差/回撤（`C6` DEV RelDD `-9.83%` vs `-5.20%`，2026 Beta 恶化至 `0.498`）为代价，不宜直接替代低跟踪误差指数增强基线，留作后续风险约束组合研究参考。
4. **27 点邻域稳定性验证**：围绕 `EMA ∈ {0.25, 0.30, 0.35} × Hyst ∈ {40/60, 35/65, 30/70} × RelNTR ∈ {0%, 15%, 25%}` 的全部 27 组参数，DEV IR 紧凑分布在 `[1.360, 1.556]`（标准差 `0.055`），无孤立尖峰，且 **26/27 组**在 2022–2025 实现正 IR。

---

## 2. 换手来源深度分解与交易价值分析（C2）

我们在每次双周调仓日提取实际漂移后持仓 $w_{\text{pre}, i}$ 与成交后持仓 $w_{\text{post}, i}$，按交易类型与信号强度区间分解每笔交易的**真实后续 10 交易日超额实现毛价值**（$\Delta w_i \cdot (r_{i, t \to t+10} - \bar{r}_{\text{CSI500}, t \to t+10})$）、精确双边成本及净交易价值（数据源自 [c2_trade_value_by_bucket.csv](file:///C:/Users/18137/.gemini/antigravity/worktrees/tscs-alpha/ts_t07_baseline_and/outputs/v3_research/t07/turnover/c2_trade_value_by_bucket.csv) 与 [c2_trade_value_by_signal_zone.csv](file:///C:/Users/18137/.gemini/antigravity/worktrees/tscs-alpha/ts_t07_baseline_and/outputs/v3_research/t07/turnover/c2_trade_value_by_signal_zone.csv)）。

### 2.1 按交易类型桶的换手与净价值分解

| 交易桶 (`bucket`) | DEV 换手(x) | DEV 占比 | DEV 毛价值(bp/yr) | DEV 成本(bp/yr) | **DEV 净价值(bp/yr)** | DEV 净值/1x TO | REUSED 换手(x) | REUSED 占比 | REUSED 毛价值 | **REUSED 净价值** | REUSED 净值/1x TO |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `resize_med_15_40bp`（中幅调仓） | 1.37 | 20.31% | +46.64 | 39.38 | **+7.26** | +5.30 | 1.14 | 18.40% | +62.28 | **+32.10** | +28.09 |
| `exit_boundary_50pct`（50%边界卖出） | 0.95 | 14.06% | +31.41 | 37.94 | **-6.54** | **-6.89** | 0.94 | 15.09% | -6.33 | **-38.82** | **-41.42** |
| `entry_boundary_50pct`（50%边界买入） | 0.94 | 13.90% | +27.75 | 18.77 | **+8.98** | +9.57 | 1.19 | 19.14% | +17.64 | **-6.13** | **-5.16** |
| `resize_tiny_lt15bp`（微调 <15bp） | 0.93 | 13.74% | +36.30 | 26.66 | **+9.65** | +10.40 | 1.10 | 17.78% | +1.18 | **-27.57** | **-24.97** |
| `exit_deep_signal`（深负信号清仓） | 0.89 | 13.18% | +60.76 | 35.57 | **+25.19** | **+28.33** | 0.88 | 14.16% | +74.99 | **+44.04** | **+50.09** |
| `resize_large_ge40bp`（大幅调仓 ≥40bp） | 0.84 | 12.42% | +14.57 | 25.20 | **-10.63** | **-12.69** | 0.42 | 6.75% | -18.19 | **-29.87** | **-71.23** |
| `entry_high_conviction`（高分建仓） | 0.73 | 10.77% | +68.18 | 14.54 | **+53.64** | **+73.77** | 0.45 | 7.23% | -32.39 | **-41.37** | **-92.13** |
| `exit_index_removed`（指数调出被动卖出） | 0.11 | 1.62% | +4.45 | 4.37 | **+0.08** | +0.75 | 0.09 | 1.46% | -20.79 | **-24.10** | -265.46 |

此外，价格漂移反向再平衡（`drift_rebalance_share`）在 DEV 仅占总换手的 **`3.62%`**（每次调仓 `0.94%` 单边）。

### 2.2 按信号强度区间的交易价值分解

| 信号区间 (`sig_zone`) | DEV 换手占比 | DEV 毛价值(bp/yr) | **DEV 净价值(bp/yr)** | DEV 净值/1x TO | REUSED 换手占比 | REUSED 毛价值 | **REUSED 净价值** |
|---|---:|---:|---:|---:|---:|---:|---:|
| `z_ge_+1.0_top`（头部强信号） | 19.07% | +87.70 | **+59.59** | +46.29 | 14.52% | +0.31 | **-19.12** |
| `z_+0.4_to_+1.0_mid`（中上信号） | 37.95% | +93.53 | **+23.76** | +9.28 | 42.03% | +23.00 | **-41.55** |
| `z_0.0_to_+0.4_boundary`（清零边界上方） | **21.70%** | +42.36 | **-4.78** | **-3.26** | **23.95%** | -18.11 | **-61.47** |
| `z_-0.5_to_0.0_cutoff`（清零边界下方） | **10.92%** | +12.43 | **-17.03** | **-23.12** | **9.28%** | +19.41 | **-0.64** |
| `z_lt_-0.5`（尾部深负信号） | 8.73% | +49.59 | **+26.01** | **+44.15** | 8.76% | +74.57 | **+55.17** |
| `non_member_or_missing` | 1.62% | +4.45 | +0.08 | +0.71 | 1.47% | -20.79 | -24.10 |

**关键经济诊断**：
- 位于 50% 清零临界线附近（$z \in [-0.5, +0.4]$）的反复进出消耗了 **32.6%（DEV）/ 33.2%（REUSED）** 的全部换手，却在 DEV 产生 **`-21.81 bp/yr`** 净亏损、在 REUSED 产生 **`-62.11 bp/yr`** 净亏损！这从第一性原理上直接证明：**用滞回区间（Hysteresis）替换 50% 硬切线是靶向切除负价值交易的最精准手术刀**。
- 在 2022–2025，模型多头顶部（`entry_high_conviction` 与 $z \ge +1.0$）受低换手风格反转拖累（详见 [TS_T07_Risk_and_Benchmark.md](file:///C:/Users/18137/.gemini/antigravity/worktrees/tscs-alpha/ts_t07_baseline_and/docs/v3/TS_T07_Risk_and_Benchmark.md)），真正稳定盈利的是**避开尾部弱股（$z < -0.5$）**与**降低无谓边界换手**。

### 2.3 组件级换手归因消融（C2）

| 归因消融实验 | DEV 毛超额 | DEV 净超额 | DEV IR | DEV 换手(x) | 相对 B0_Clean 换手变化 | DEV 毛收益保留率 |
|---|---:|---:|---:|---:|---:|---:|
| `B0_Clean_ExactInd`（全组件基线） | 9.36% | 7.19% | 1.635 | 6.66x | — | 100.0% |
| `C2_Abl_NoOrth`（去掉 35% 风格正交） | 9.51% | 7.39% | 1.623 | 6.51x | -0.15x | 101.6% |
| `C2_Abl_NoIndCap`（去掉 1.5% 行业上限） | 9.22% | 7.06% | 1.596 | 6.65x | -0.01x | 98.5% |
| `C2_Abl_NoTailDrop`（去掉 50% 清零） | 7.38% | 5.64% | 1.534 | 5.45x | -1.21x | 78.9% |
| `C2_Abl_LinearTilt`（改用线性倾斜） | 5.85% | 4.53% | 1.473 | 4.17x | -2.49x | 62.5% |

风格正交（`0.15x`）与行业上限（`0.01x`）几乎不贡献额外换手；换手主体来自**指数倾斜（`exp`）**与**50% 尾部硬清零（`1.21x`）**。

---

## 3. 信号平滑自相关与 IC 衰减诊断（C3-1）

（数据源自 [c3_ema_autocorr_and_ic_decay.csv](file:///C:/Users/18137/.gemini/antigravity/worktrees/tscs-alpha/ts_t07_baseline_and/outputs/v3_research/t07/turnover/c3_ema_autocorr_and_ic_decay.csv)）

| `ema_alpha` | 双周信号秩自相关 | DEV 10d RankIC | DEV 20d RankIC | DEV 60d RankIC | REUSED 22–25 10d RankIC |
|---:|---:|---:|---:|---:|---:|
| `1.00`（无平滑原始打分） | 0.5223 | 9.04% | 9.70% | 9.96% | 7.07% |
| `0.50`（V2.0 现状） | 0.8294 | 8.78% | 9.68% | **10.41%** | **7.30%** |
| `0.30` | 0.9133 | 7.96% | 9.00% | 9.95% | 7.18% |
| `0.20` | 0.9499 | 7.20% | 8.26% | 9.37% | 6.96% |
| `0.15` | 0.9664 | 6.63% | 7.68% | 8.92% | 6.72% |
| `0.10` | 0.9812 | 5.87% | 6.88% | 8.21% | 6.22% |

**发现**：A1 模型的信号具有明显的长持续期特征（60d IC 高于 10d IC），`ema_alpha = 0.30` 将双周秩自相关从 `0.829` 提至 `0.913`，而 2022–2025 10d RankIC 几乎无损（`7.30% -> 7.18%`），DEV 60d RankIC 仍达 `9.95%`。

---

## 4. 六类组合优化方法单因素与有限组合全量对比（C3）

下表列出全部预注册候选方案在 **DEV（2013–2021，选型期）** 与 **REUSED（2022–2025，复用评测期，仅透明报告）** 的核心表现，以及与 `B0_Clean_ExactInd` 同日期配对检验（含 Holm-Bonferroni 多重检验调整，源自 [c3_turnover_optimization_summary.csv](file:///C:/Users/18137/.gemini/antigravity/worktrees/tscs-alpha/ts_t07_baseline_and/outputs/v3_research/t07/turnover/c3_turnover_optimization_summary.csv)）。

| 方案 (`Variant`) | 家族 | DEV 毛超额 | DEV 净超额 | DEV IR | DEV 换手(x) | DEV 毛保留率 | 配对 $\Delta\text{IR}$ (DEV) | 配对 NW $t$ (DEV) | Holm $p$ | REUSED 净超额 | REUSED IR | REUSED 换手(x) | 持仓数 | Active Share |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `B0_Frozen_V2` | Baseline | 9.37% | 7.20% | 1.639 | 6.66x | 100.1% | +0.004 | +0.54 | — | +0.19% | -0.052 | 6.09x | 246 | 0.519 |
| `B0_Clean_ExactInd` | Baseline | 9.36% | 7.19% | 1.635 | 6.66x | 100.0% | 0.000 | 0.00 | — | +0.18% | -0.055 | 6.10x | 246 | 0.519 |
| `C1_EMA_030` | C3-1 EMA | 8.27% | 6.73% | 1.512 | 4.78x | 88.4% | -0.123 | -1.48 | 0.747 | +0.64% | +0.036 | 4.36x | 247 | 0.519 |
| `C1_EMA_020` | C3-1 EMA | 7.53% | 6.34% | 1.419 | 3.68x | 80.4% | -0.215 | -1.61 | 0.747 | +0.73% | +0.056 | 3.38x | 247 | 0.518 |
| `C1_EMA_015` | C3-1 EMA | 7.07% | 6.09% | 1.363 | 3.07x | 75.6% | -0.272 | -1.70 | 0.711 | +0.82% | +0.075 | 2.85x | 248 | 0.517 |
| `C2_Freq_4w` | C3-2 Cadence | 7.93% | 6.68% | 1.576 | 3.87x | 84.7% | -0.059 | -0.69 | 1.000 | -0.33% | -0.162 | 3.38x | 245 | 0.520 |
| `C2_Freq_6w` | C3-2 Cadence | 6.02% | 5.15% | 1.247 | 2.76x | 64.4% | -0.387 | -2.38 | 0.155 | +0.53% | +0.007 | 2.38x | 244 | 0.523 |
| `C2_Staggered_2tranche_4w` | C3-2 Cadence | 7.71% | 6.17% | 1.482 | 4.77x | 82.4% | -0.153 | -3.04 | 0.026 | +0.46% | +0.006 | 4.36x | 292 | 0.485 |
| `C3_Hyst_40_60` | C3-3 Hyst | 9.14% | 7.17% | 1.620 | 6.07x | 97.7% | -0.015 | -0.25 | 1.000 | +0.45% | +0.005 | 5.46x | 241 | 0.537 |
| **`C3_Hyst_35_65`** | **C3-3 Hyst** | **9.30%** | **7.37%** | **1.643** | **5.92x** | **99.4%** | **+0.008** | **+0.59** | **1.000** | **+0.49%** | **+0.014** | **5.26x** | **238** | **0.547** |
| `C4_NTR_05bp` | C3-4 NTR | 7.45% | 5.91% | 1.526 | 4.80x | 79.6% | -0.109 | -5.65 | 0.000 | +0.52% | +0.020 | 4.39x | 474 | 0.440 |
| `C4_NTR_10bp` | C3-4 NTR | 6.19% | 5.03% | 1.438 | 3.65x | 66.1% | -0.197 | -5.41 | 0.000 | +0.67% | +0.056 | 3.28x | 471 | 0.388 |
| `C4_NTR_25bp` | C3-4 NTR | 3.55% | 2.97% | 1.029 | 1.86x | 37.9% | -0.606 | -5.70 | 0.000 | +0.63% | +0.052 | 1.51x | 445 | 0.298 |
| `C4_NTR_50bp` | C3-4 NTR | 2.10% | 1.86% | 0.692 | 0.80x | 22.4% | -0.943 | -5.03 | 0.000 | +0.77% | +0.074 | 0.61x | 377 | 0.300 |
| **`C4_NTR_Rel20pct`** | **C3-4 NTR** | **8.13%** | **6.54%** | **1.593** | **4.93x** | **86.9%** | **-0.042** | **-3.06** | **0.026** | **+0.38%** | **-0.015** | **4.47x** | **407** | **0.485** |
| `C4_NTR_Rel30pct` | C3-4 NTR | 7.51% | 6.11% | 1.543 | 4.36x | 80.2% | -0.092 | -3.60 | 0.004 | +0.45% | -0.000 | 3.97x | 426 | 0.465 |
| `C5_BarraQP_lam3_kap003` | C3-5 QP | 7.57% | 6.41% | 1.242 | 3.61x | 80.9% | -0.392 | -0.48 | 1.000 | +1.77% | +0.331 | 2.61x | 91 | 0.812 |
| `C5_BarraQP_lam3_kap006` | C3-5 QP | 4.14% | 3.64% | 0.793 | 1.64x | 44.3% | -0.842 | -2.60 | 0.093 | +2.08% | +0.398 | 1.23x | 129 | 0.769 |
| `C6_MarginalNetBenefit_Gate` | C3-6 Gate | 10.76% | 9.23% | 1.486 | 4.65x | 115.0% | -0.149 | +1.61 | 0.747 | +2.95% | +0.358 | 1.72x | 116 | 0.801 |
| **`C_Combo_1_EMA030_Hyst35_65`** | **Combo** | **8.09%** | **6.73%** | **1.492** | **4.21x** | **86.5%** | **-0.143** | **-1.22** | — | **+0.62%** | **+0.036** | **3.73x** | **238** | **0.545** |
| **`C_Combo_2_EMA030_Hyst35_65_RelNTR20`** | **Combo** | **6.73%** | **5.80%** | **1.437** | **2.92x** | **71.9%** | **-0.198** | **-2.84** | — | **+1.05%** | **+0.126** | **2.48x** | **361** | **0.463** |
| `C_Combo_3_Stagger2_Hyst35_65_RelNTR20` | Combo | 6.11% | 5.07% | 1.380 | 3.29x | 65.3% | -0.255 | -4.45 | — | +0.88% | +0.101 | 2.81x | 438 | 0.403 |
| `C_Combo_4_EMA025_Hyst40_60_RelNTR20` | Combo | 6.55% | 5.70% | 1.376 | 2.68x | 70.0% | -0.259 | -2.65 | — | +0.85% | +0.083 | 2.29x | 352 | 0.473 |

### 关键机制对比解读

1. **为什么 `C3_Hyst_35_65` 是唯一实现 DEV 净收益与 IR 双提升的机制？**
   每减少 1x 换手，净收益反向**增加 `+24.83 bp/yr`**（其他所有减换手机制在 DEV 默认 15bp 费率下均为负边际置换，因为 DEV 期间 A1 毛超额极高 `9.36%/yr`，足以覆盖 15bp 交易成本，只有 50% 边界反复清仓的交易在 DEV 本身就是负净值！）。
2. **为什么固定绝对免交易区间（`C4_NTR_25bp/50bp`）会失败，而相对免交易区间有效？**
   中证 500 组合平均单股权重仅 20bp（Top 权重 1%–3%，尾部小权股仅 5–15bp）。25bp 固定阈值会导致绝大多数中小权股永久僵化、持仓膨胀至 445 只、Active Share 萎缩至 `0.30`。按当前持仓比例设定免交易带（`Rel20pct`）天然适配不同市值权重。
3. **为什么不直接选用 `C6_MarginalNetBenefit_Gate` 或 `C5_BarraQP` 作为低 TE 增强基线？**
   - `C6`（完全因果：仅用过去 78 周截断斜率估计边际 alpha）通过只交易远高于持仓平均分的股票，将组合浓缩为 **116 只高集中度股票**（Top10 权重 `27.3%`、Active Share `0.801`），使 DEV TE 扩至 `5.98%`（RelDD `-9.83%` vs `-5.20%`），且 2026 Beta 骤降至 **`0.498`**；
   - `C5_BarraQP_lam3_kap003` 浓缩至 **91 只股票**（DEV TE `5.12%`、RelDD `-7.01%`、DEV IR 仅 `1.242`、2016–2018 子区间 IR 跌至 `0.611`）。两者更适合作为后续独立“高集中度/Barra QP 风格约束策略”轨道，而非直接取代 240+ 股低跟踪误差指数增强基线。

---

## 5. 交易成本压力测试、子区间稳定性与邻域稳健性（C5）

### 5.1 交易成本压力测试矩阵（单边费率 0 / 10 / 15 / 20 / 30 bp）

（数据源自 [c5_cost_stress_matrix.csv](file:///C:/Users/18137/.gemini/antigravity/worktrees/tscs-alpha/ts_t07_baseline_and/outputs/v3_research/t07/turnover/c5_cost_stress_matrix.csv)）

| 方案 | 0bp FULL IR | 15bp DEV IR | 15bp REUSED IR | **30bp DEV IR** | **30bp REUSED 净超额** | **30bp REUSED IR** | **30bp FULL IR** |
|---|---:|---:|---:|---:|---:|---:|---:|
| `B0_Frozen_V2` | 1.506 | 1.638 | -0.085 | 1.141 | -1.79% | -0.455 | 0.598 |
| `B0_Clean_ExactInd` | 1.503 | 1.634 | -0.087 | 1.137 | -1.80% | -0.457 | 0.595 |
| `C3_Hyst_35_65` | 1.475 | **1.642** | -0.014 | 1.206 | -1.22% | -0.332 | 0.685 |
| `C1_EMA_030` | 1.314 | 1.511 | +0.013 | 1.155 | -0.78% | -0.248 | 0.670 |
| `C4_NTR_Rel20pct` | 1.374 | 1.592 | -0.039 | 1.197 | -1.08% | -0.321 | 0.667 |
| **`C_Combo_1_EMA030_Hyst35_65`** | 1.263 | 1.491 | +0.017 | **1.182** | -0.60% | -0.208 | **0.704** |
| **`C_Combo_2_EMA030_Hyst35_65_RelNTR20`** | 1.167 | 1.435 | **+0.113** | **1.196** | **+0.24%** | **-0.044** | **0.750** |
| `C5_BarraQP_lam3_kap003` | 1.176 | 1.241 | +0.317 | 1.024 | +0.91% | +0.149 | 0.770 |
| `C6_MarginalNetBenefit_Gate` | 1.294 | 1.485 | +0.353 | 1.243 | +2.37% | +0.273 | 0.920 |

**成本韧性结论**：
- 当单边综合交易成本（佣金 + 印花税 + 冲击滑点）从 15bp 抬升至 30bp 时，原始 `B0_Frozen_V2` 的全期 IR 从 `1.048` 断崖式跌至 `0.598`（REUSED 净超额 `-1.79%/yr`）；
- `C_Combo_1_EMA030_Hyst35_65` 在 30bp 下全期 IR 保持 `0.704`（DEV IR `1.182` 反超 B0）；
- `C_Combo_2_EMA030_Hyst35_65_RelNTR20` 在 30bp 高摩擦下全期 IR 达 `0.750`（`+0.152` vs B0），即使在最艰难的 2022–2025 期间仍保持 **`+0.24%/yr`** 正几何净超额！

### 5.2 滚动子区间一致性（Walk-Forward Subperiods）

（数据源自 [c3_walkforward_subperiods.csv](file:///C:/Users/18137/.gemini/antigravity/worktrees/tscs-alpha/ts_t07_baseline_and/outputs/v3_research/t07/turnover/c3_walkforward_subperiods.csv)）

| 方案 | DEV 2013–2015 IR | DEV 2016–2018 IR | DEV 2019–2021 IR | REUSED 2022–2025 IR |
|---|---:|---:|---:|---:|
| `B0_Clean_ExactInd` | 2.295 | 1.755 | 0.954 | -0.055 |
| `C3_Hyst_35_65` | **2.341** | 1.743 | **0.960** | +0.014 |
| `C4_NTR_Rel20pct` | 2.202 | 1.774 | 0.938 | -0.015 |
| `C_Combo_1_EMA030_Hyst35_65` | 2.123 | **1.843** | 0.783 | +0.036 |
| `C_Combo_2_EMA030_Hyst35_65_RelNTR20` | 2.037 | 1.827 | 0.756 | **+0.126** |
| `C5_BarraQP_lam3_kap003` | 1.944 | 0.611 | 1.068 | +0.331 |

可见 `C2_Freq_4w` 在 2019–2021 看似强（`1.221`），但在 2022–2025 反而比 B0 更差（`-0.162`），说明单纯拉长单批次调仓间隔会引入显著的调仓时点运气风险；而 `C3_Hyst_35_65` 与 `C_Combo_1 / C_Combo_2` 在 4 个子区间均平稳有序。

### 5.3 27 点邻近参数稳定性网格

（数据源自 [c5_neighbor_stability_grid.csv](file:///C:/Users/18137/.gemini/antigravity/worktrees/tscs-alpha/ts_t07_baseline_and/outputs/v3_research/t07/turnover/c5_neighbor_stability_grid.csv)）

在 `ema_alpha ∈ {0.25, 0.30, 0.35}` × `(hyst_sell/buy) ∈ {40/60, 35/65, 30/70}` × `ntr_rel ∈ {0%, 15%, 25%}` 共 27 组邻近参数中：
- **DEV IR**：最小值 `1.360`，最大值 `1.556`，标准差 **`0.055`**，单调平滑无突变；
- **DEV 换手**：平滑覆盖 `[2.33x, 4.78x]`（较 `B0` 降幅 `28%–65%`）；
- **REUSED 2022–2025 表现**：**26 / 27 组**实现正 IR（最高 `+0.118`，净超额 `+0.40%` 至 `+1.02%/yr`），全部 27 组均优于 `B0_Clean`（`-0.055` / `+0.18%`），充分证明改进来自稳定的摩擦削减机制，而非参数过拟合。

---

## 6. T07-C 结论与向 T07-H 基线融合的传递

- **预注册 DEV 达标主方案（`B0_Efficient`）**：`C_Combo_1_EMA030_Hyst35_65`（DEV 换手 `4.21x`、毛收益保留 `86.5%`、零持仓膨胀），外加深度成本控制对照 `B0_Efficient_Deep`（`C_Combo_2_EMA030_Hyst35_65_RelNTR20`，换手 `2.92x`）与无损滞回单机制 `C3_Hyst_35_65`（DEV IR `1.643`），三者同步进入 [TS_T07_Final_Decision.md](file:///C:/Users/18137/.gemini/antigravity/worktrees/tscs-alpha/ts_t07_baseline_and/docs/v3/TS_T07_Final_Decision.md) 与 D2 因果 Beta 控制机制进行联合评估。
- **诚实限制**：降低换手本身**只能修复成本侵蚀，无法消除 2022–2025 低换手风格失效造成的毛超额衰减**（`9.36% -> 1.88%`）；因此组合效率优化是必要的基础修复，而非替代新信息源（如文本/基本面质量因子）的银弹。
