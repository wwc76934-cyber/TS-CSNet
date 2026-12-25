# TS-T08-G：两阶段 Alpha 建模、双模型 Embedding 收益与 `B0_Prime` 组合价值报告

> **核心脚本与产物**：[v3_t08_05_two_stage_alpha_and_portfolio.py](file:///C:/Users/18137/.gemini/antigravity/worktrees/tscs-alpha/ts_t07_baseline_and/scripts/v3_t08_05_two_stage_alpha_and_portfolio.py) | [g2_market_prepricing_and_drift_dev.csv](file:///C:/Users/18137/.gemini/antigravity/worktrees/tscs-alpha/ts_t07_baseline_and/outputs/v3_research/t08/two_stage_alpha/g2_market_prepricing_and_drift_dev.csv) | [g3_conditional_event_factor_tests_dev.csv](file:///C:/Users/18137/.gemini/antigravity/worktrees/tscs-alpha/ts_t07_baseline_and/outputs/v3_research/t08/two_stage_alpha/g3_conditional_event_factor_tests_dev.csv) | [g4_b0_prime_portfolio_fusion_dev.csv](file:///C:/Users/18137/.gemini/antigravity/worktrees/tscs-alpha/ts_t07_baseline_and/outputs/v3_research/t08/two_stage_alpha/g4_b0_prime_portfolio_fusion_dev.csv) | [t08_g_two_stage_alpha_summary.json](file:///C:/Users/18137/.gemini/antigravity/worktrees/tscs-alpha/ts_t07_baseline_and/outputs/v3_research/t08/two_stage_alpha/t08_g_two_stage_alpha_summary.json)  
> **严格样本与防伪纪律**：全部测试锁定于 **DEV OOF（2016–2021）**，**零触碰 2022–2025 确认期与 2026 收益**；事件因子检验严格限定于事件股票子集，绝不零填充；组合融合严格固定冻结 `B0_Prime` 参数与预注册权重 `lambda = 0.15`；`M7_Qwen3_4B` 全量叠加标记为 **`PENDING_ROUND2_APPROVAL`**。

---

## 一、核心结论（纳入 Colab 双模型实测后的最终分层证据）

1. **市场提前定价吞噬绝大部分预告质量超额（G2）**：
   - `OOF_F1_Numeric_Quality` 在公告前 10 日已提前上涨 `+4.24%`、开盘跳空 `+3.39%`（合计 **`+7.63%`** 提前定价），可交易开盘后 20 日多空价差仅 `+0.38%`（`t = 0.36`）。
2. **条件事件子集收益检验（G3）—— `Qwen3-Embedding-0.6B` 与 `BAAI/bge-m3` 均未复现正残差 Alpha**：
   - 此前本地 24M `bge-small-zh-v1.5` 残差曾出现 20d 偏 RankIC `+3.62%`（`t = 2.49, p = 0.0127`），引发“是否属于模型偶然/预训练先验”的高度警惕；
   - **第一轮 Colab 双 1024d 大模型实测给出了清晰答案**：
     - **`OOF_F1_Qwen3_0.6B_Resid`**：Raw 20d IC = **`-2.28%` (`t = -1.23`)**，Partial-V2 IC = **`-2.05%` (`t = -1.13, p = 0.258`)**，Style+V2 IC = **`-1.97%`**（`F2` 残差 `-0.66%`, `p = 0.498`）；
     - **`OOF_F1_BGE_M3_Resid`**：Raw 20d IC = **`+0.37%` (`t = +0.24`)**，Partial-V2 IC = **`+1.77%` (`t = +1.36, p = 0.175`)**，Style+V2 IC = **`+1.31%`**（`F2` 残差 `-1.68%`, `p = 0.822`）；
   - 两款更强的 1024d 现代中文 Embedding 均未给出统计显著的独立残差股票收益预测力，彻底否定了将此前小模型单一残差 IC 视为稳健 Alpha 的冲动。
3. **冻结 `B0_Prime` 真实交易组合层（G4）—— 仅 `G5_DeepRisk_PDF` 尾部风控显著有效，所有预告文本/Embedding 叠加均无效**：
   - 双周截面预告覆盖率均值仅 **`15.34%`**（中位数 `15.0%`）；在冻结 `B0_Prime`（`OOF_IR = 1.1674`, 年化净超额 `5.427%`, 换手 `4.266x`）上：
     - `G3b_Qwen3_0.6B_Resid`：`IR = 1.1611`（`ΔIR = -0.0063`, NW `t = +0.032, p = 0.974`）；
     - `G4b_Qwen3_0.6B_Full`：`IR = 1.1535`（`ΔIR = -0.0139`, NW `t = -0.264, p = 0.792`）；
     - `G3c_BGE_M3_Resid`：`IR = 1.1662`（`ΔIR = -0.0012`, NW `t = -0.287, p = 0.775`）；
     - `G4c_BGE_M3_Full`：`IR = 1.1673`（`ΔIR = -0.0001`, NW `t = -0.073, p = 0.942`）；
     - **`G5_B0Prime_Plus_DeepRisk_PDF`（唯一统计显著的真实组合升级）**：年化净超额 **`5.856%`（`+42.9 bp/yr`）**，IR **`1.2630`（`ΔIR = +0.0956`, 配对 NW `t = +3.485, p = 0.0005`）**，相对最大回撤收窄（`-4.972% → -4.875%`）；
     - 将 `Qwen3_0.6B_Resid` 叠加在 `DeepRisk_PDF` 上（`G6b`，`IR = 1.2264, t = 1.628`）反而**稀释**了纯 `G5_DeepRisk_PDF` 的显著收益并抬高换手至 `4.415x`！

---

## 二、G3：事件股票子集条件 20d 因子检验汇总（DEV OOF 2016–2021）

| 条件因子（仅事件股票子集，`N = 3,424–3,590`, 严禁零填充） | 期限 | Raw Q-IC (`NW t`) | Partial-V2 Q-IC (`NW t`, `p`) | Style+V2 Q-IC (`NW t`) |
| :--- | :---: | :---: | :---: | :---: |
| `OOF_F1_Numeric_Quality` | 20d / `lag1` | +4.01% (`1.09`) / +0.81% | +6.10% (`1.91`, `0.056`) / +3.38% | **+8.87% (`3.44`)** / +5.34% |
| `OOF_F1_TFIDF_Resid` | 20d / `lag1` | -0.21% (`-0.08`) / -0.95% | -0.91% (`-0.36`, `0.718`) / -1.34% | -0.37% (`-0.17`) / -0.65% |
| `OOF_F1_BGE_Small_Resid`（本地 512d） | 20d / `lag1` | +5.36% (`2.83`) / +4.03% | +3.62% (`2.49`, `0.013`) / +3.05% | +3.25% (`2.52`) / +2.70% |
| **`OOF_F1_Qwen3_0.6B_Resid`（Colab 1024d）** | 20d / `lag1` | **-2.28% (`-1.23`)** / -2.11% | **-2.05% (`-1.13`, `0.258`)** / -1.38% | -1.97% (`-1.03`) / -1.35% |
| **`OOF_F1_BGE_M3_Resid`（Colab 1024d）** | 20d / `lag1` | **+0.37% (`+0.24`)** / -0.34% | **+1.77% (`+1.36`, `0.175`)** / +1.34% | +1.31% (`+1.05`) / +0.93% |
| `OOF_F2_Qwen3_0.6B_Resid` / `OOF_F2_BGE_M3_Resid` | 20d | -0.66% / -1.68% | +1.00% (`0.498`) / -0.45% (`0.822`) | +0.54% / -1.08% |
| `OOF_F4_Downside_Risk_Neg`（反向安全分） | 20d | +5.67% (`1.47`) | +5.04% (`1.32`, `0.186`) | +4.86% (`1.62`) |
| `OOF_F1_M7_Qwen3_4B_Resid` | 20d | `PENDING` | `PENDING` | `PENDING` |

---

## 三、G4：冻结 `B0_Prime` 组合融合全量对照（DEV OOF 2016–2021）

| 组合策略（冻结 `B0_Prime`，固定 `lambda=0.15`，零调参） | 状态 | 年化净超额 | IR | 相对最大回撤 | 年化单边换手 | 配对 `ΔIR` | 配对 NW `t` (`p`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `G0_B0_Prime_Frozen`（冻结主基线） | EVALUATED | 5.427% | 1.1674 | -4.972% | 4.266x | 0.0000 | 0.000 (1.000) |
| `G1_B0Prime_Plus_Numeric_F1` | EVALUATED | 5.488% | 1.1749 | -5.143% | 4.233x | +0.0075 | +0.390 (0.697) |
| `G2_B0Prime_Plus_TFIDF_Resid` | EVALUATED | 5.638% | 1.2131 | -5.154% | 4.255x | +0.0457 | +1.404 (0.160) |
| `G3_B0Prime_Plus_BGE_Small_Resid` | EVALUATED | 5.456% | 1.1741 | -5.060% | 4.237x | +0.0067 | +0.246 (0.806) |
| **`G3b_B0Prime_Plus_Qwen3_0.6B_Resid`（Colab）** | **EVALUATED** | **5.426%** | **1.1611** | -5.008% | 4.292x | **-0.0063** | +0.032 (0.974) |
| `G4b_B0Prime_Plus_Qwen3_0.6B_Full`（Colab） | EVALUATED | 5.378% | 1.1535 | -5.177% | 4.265x | -0.0139 | -0.264 (0.792) |
| **`G3c_B0Prime_Plus_BGE_M3_Resid`（Colab）** | **EVALUATED** | **5.389%** | **1.1662** | -5.109% | 4.281x | **-0.0012** | -0.287 (0.775) |
| `G4c_B0Prime_Plus_BGE_M3_Full`（Colab） | EVALUATED | 5.412% | 1.1673 | -5.173% | 4.268x | -0.0001 | -0.073 (0.942) |
| `G3d_B0Prime_Plus_M7_Qwen3_4B_Resid` | `PENDING_ROUND2_APPROVAL` | — | — | — | — | — | — |
| `G4d_B0Prime_Plus_F4_Downside` | EVALUATED | 5.488% | 1.1801 | -5.067% | 4.257x | +0.0126 | +0.498 (0.618) |
| **`G5_B0Prime_Plus_DeepRisk_PDF`（最优模块）** | **EVALUATED** | **5.856%** | **1.2630** | **-4.875%** | 4.343x | **+0.0956** | **+3.485 (0.0005)** |
| `G6_B0Prime_Plus_BGE_And_Risk` | EVALUATED | 5.862% | 1.2646 | -4.943% | 4.306x | +0.0972 | +2.516 (0.012) |
| `G6b_B0Prime_Plus_Qwen3_And_Risk`（Colab） | EVALUATED | 5.708% | 1.2264 | -4.894% | 4.415x | +0.0590 | +1.628 (0.104) |
| `G7_Placebo_ShuffledText_Overlay`（安慰剂） | EVALUATED | 5.260% | 1.1257 | -5.218% | 4.246x | -0.0417 | -1.406 (0.160) |

---

## 四、G5：多模态架构最终裁决

维持并强化 **REJECTED（拒绝端到端多模态联合训练 TS-CSNet V3.0）**：在接入两款 1024 维现代中文 Embedding 后，业绩预告文本在经营预测（F1/F2）、条件收益（G3）与组合融合（G4）三层均未能超越既有强基线，进一步证实**“冻结量价核心 `B0_Prime` + 模块化重大风险公告事件风控外挂（`H_R5 / G5`）”**是当前唯一具有扎实经济显著性的演进路线。
