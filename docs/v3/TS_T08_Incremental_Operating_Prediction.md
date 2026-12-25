# TS-T08-F：文本增量经营预测、严格 OOF 残差学习与 12 项安慰剂验证报告

> **核心代码与脚本**：[models.py](file:///C:/Users/18137/.gemini/antigravity/worktrees/tscs-alpha/ts_t07_baseline_and/tscs_alpha/v3/semantic_models/models.py) | [placebos.py](file:///C:/Users/18137/.gemini/antigravity/worktrees/tscs-alpha/ts_t07_baseline_and/tscs_alpha/v3/semantic_models/placebos.py) | [v3_t08_04_incremental_operating_and_placebos.py](file:///C:/Users/18137/.gemini/antigravity/worktrees/tscs-alpha/ts_t07_baseline_and/scripts/v3_t08_04_incremental_operating_and_placebos.py)  
> **实证产物**：[f1_incremental_operating_ladder_dev.csv](file:///C:/Users/18137/.gemini/antigravity/worktrees/tscs-alpha/ts_t07_baseline_and/outputs/v3_research/t08/incremental_operating/f1_incremental_operating_ladder_dev.csv) | [f2_fusion_architecture_ablation_dev.csv](file:///C:/Users/18137/.gemini/antigravity/worktrees/tscs-alpha/ts_t07_baseline_and/outputs/v3_research/t08/incremental_operating/f2_fusion_architecture_ablation_dev.csv) | [f4_all_12_placebos_f1_dev.csv](file:///C:/Users/18137/.gemini/antigravity/worktrees/tscs-alpha/ts_t07_baseline_and/outputs/v3_research/t08/incremental_operating/f4_all_12_placebos_f1_dev.csv) | [f5_yearly_stability_f1_dev.csv](file:///C:/Users/18137/.gemini/antigravity/worktrees/tscs-alpha/ts_t07_baseline_and/outputs/v3_research/t08/incremental_operating/f5_yearly_stability_f1_dev.csv)  
> **样本与公平性纪律**：严格锁定 DEV（2016–2021 Walk-Forward，`label_available_at <= train_cutoff <= 2021-12-31`），使用 **C2 最强非线性数值基线 `M3_FullNum_GBDT (N6)`** 作为对照门槛，全部文本残差学习严格采用 **内层时间滚动 OOF 数值残差（`Y − Y_hat_num_OOF`）**，杜绝样本内残差泄漏。

---

## 一、核心研究发现（诚实负面结果与机制洞察）

本专项给出了 TS-T08 最具科学价值的**严格负面与边界界定结论**：

1. **独立看，业绩预告原因文本确实携带真实、非数字的未来经营预测力（全部安慰剂验证通过）**：
   - 在完全剥离当期重叠的下一独立季度扣非净利任务（`F1_NextQ_DeductNP`）上，全文 TF-IDF 独立季均 RankIC **`21.46%` (`t=9.51`)**，去企业身份匿名（`P4`）达 **`21.70%`**，去全部数字纯语义（`P5`）达 **`21.21%` (`t=10.29`)**，本地冻结 `BAAI/bge-small-zh-v1.5` 达 **`14.33%` (`t=6.39`)**；
   - 而全部破坏性安慰剂均准确归零：同行业同季度错配 `P1`（10 种子均值 **`+0.39%`**）、同公司历史文本 `P2`（**`+0.64%`**）、仅保留数字 `P6`（**`+1.19%`**）、长度匹配模板 `P8`（**`+2.11%`**）、标签置换 `P10`（10 种子均值 **`+0.07%`**）、超 1 年陈旧文本 `P11`（**`+0.18%`**）。
2. **但是，一旦控制最强非线性结构化数值基线 `M3_FullNum_GBDT (N6)`，东方财富简短业绩变动原因摘要未呈现经 Holm-Bonferroni 校正显著的正增量**：
   - 在 `F1_NextQ_DeductNP` 上，`M3_FullNum_GBDT` 已达 **`36.61%` (`Pooled=37.49%, R²=8.06%`)**；叠加 OOF TF-IDF 残差（`M5`）为 `36.23%`（`Δ = -0.39 pp`, NW `t = -1.81`, Holm `p = 0.349`），叠加去数字 TF-IDF（`M5b`）为 `36.23%`（`Δ = -0.39 pp`），叠加 PCA16 压缩后的 `BGE-small-zh`（`M6b`）为 `36.54%`（`Δ = -0.08 pp, t = -0.12`, 14/23 季为正）；
   - 在 `F2_Future2Q_DeductNP`（`M3 = 32.92%`）、`F1_NextQ_OpProfit`（`M3 = 35.86%`）、`F1_NextQ_GrossMarginChg`（`M3 = 26.43%`）、`F3_Persist_Binary`（`M3 ROC-AUC = 0.6481`）与 `F4_Downside_Risk`（`M3 ROC-AUC = 0.7678`）上，所有传统 NLP 与本地 24M `bge-small-zh` 残差叠加均未能超越 `M3_FullNum_GBDT`；
   - **唯一呈弱正向边际苗头的子任务**：在 **`F2_Future2Q_OCF_Quality`（未来两季经营现金流与盈利匹配质量）** 上，`M3_FullNum_GBDT = 40.88%`，叠加去数字 TF-IDF（`M5b`）升至 **`41.20%` (`Δ = +0.33 pp`, NW `t = +1.85, p = 0.065`, 15/22 季为正，Block-Boot 95% CI `[+0.06 pp, +0.70 pp]`)**，叠加 `BGE` 语义原型（`M6d`）升至 **`41.35%` (`Δ = +0.47 pp`, `t = +1.59, p = 0.112`)**，但经多重检验校正后（Holm `p = 0.260 / 0.335`）仍属 **INCONCLUSIVE**。
3. **高维 Embedding 过拟合的教科书级实证（F3）**：
   - 将未压缩的 512 维 `BGE-small-zh` 向量直接用 Ridge（`M6`）或 8 维监督 PLS（`M6c`）拟合约 2,000 条内层 OOF 残差时，发生了严重维度过拟合——`F1` 下滑 **`-6.13 pp` (`t = -4.85`)**、`F2` 下滑 **`-7.98 pp` (`t = -5.09`)**；
   - 改用严格训练窗内无监督 **PCA16（`M6b`）**、**直接融合 PCA16（`F2_DirectFusion`）** 或 **2 维语义原型余弦（`M6d`）** 后，几乎完全消除了高维过拟合（`Δ` 从 `-6.13 pp` 收窄至 `-0.08 pp`），强力印证了“禁止将高维 Embedding 未经验证直接输入复杂网络”的研究规范。

---

## 二、F1：全模型阶梯实测对比（`M0–M6`，严格公共样本 DEV 2016–2021）

### 2.1 连续核心任务：`F1`（下一独立单季）、`F2`（未来两独立单季）与 `F2_OCF_Quality`

| 模型 | `F1_NextQ_DeductNP` Q-IC (`Δ vs M3`, NW `t`, Holm `p`) | `F2_Future2Q_DeductNP` Q-IC (`Δ vs M3`, NW `t`) | `F2_OCF_Quality` Q-IC (`Δ vs M3`, NW `t`) | `F1` 毛利率变化 Q-IC |
| :--- | :---: | :---: | :---: | :---: |
| `M0_Hist_Persist`（历史持续性） | 26.39% (-10.23 pp) | 21.08% (-11.84 pp) | -2.97% (-43.84 pp) | 10.34% |
| `M1_Struct_Forecast`（纯预告结构化数字） | 28.71% (-7.90 pp) | 23.01% (-9.91 pp) | 15.92% (-24.96 pp) | 13.95% |
| `M2_Forecast_PIT_Fin`（+历史 PIT 财报） | 32.50% (-4.12 pp) | 28.18% (-4.74 pp) | 39.28% (-1.60 pp) | 24.87% |
| `M3_FullNum_Ridge`（全量数值线性 Ridge） | 33.84% (-2.77 pp) | 29.33% (-3.59 pp) | 39.77% (-1.11 pp) | 24.57% |
| **`M3_FullNum_GBDT`（最强数值对照基准）** | **36.61%** (Base) | **32.92%** (Base) | **40.88%** (Base) | **26.43%** (Base) |
| `M4_M3_Plus_Lexicon_OOF`（+金融词典残差） | 36.41% (-0.20 pp, `t=-0.50`, `Hp=1.00`) | 31.95% (-0.98 pp, `t=-1.58`) | 40.47% (-0.41 pp, `t=-2.86`) | 26.41% |
| `M5_M3_Plus_TFIDF_OOF`（+字符 TF-IDF 残差） | 36.23% (-0.39 pp, `t=-1.81`, `Hp=0.35`) | 31.95% (-0.97 pp, `t=-1.83`) | 41.18% (`+0.30 pp`, `t=+1.30`) | 26.14% |
| `M5b_M3_Plus_DeNum_TFIDF_OOF`（+去数字 TF-IDF） | 36.23% (-0.39 pp, `t=-1.67`, `Hp=0.38`) | 32.18% (-0.74 pp, `t=-1.34`) | **41.20%** (`+0.33 pp`, `t=+1.85`) | 26.17% |
| `M6_M3_Plus_BGE_Ridge_OOF`（+512d BGE Ridge） | 30.49% (-6.13 pp, `t=-4.85`) ❌ 过拟合 | 24.94% (-7.98 pp, `t=-5.09`) ❌ | 36.66% (-4.22 pp) ❌ | 20.81% |
| **`M6b_M3_Plus_BGE_PCA16_OOF`（+PCA16 压缩）** | **36.54%** (-0.08 pp, `t=-0.12`, 14/23Q+) | 31.75% (-1.17 pp, `t=-1.30`) | 41.07% (`+0.19 pp`, `t=+0.65`) | 25.61% |
| `M6c_M3_Plus_BGE_PLS8_OOF`（+监督 PLS8） | 31.11% (-5.51 pp, `t=-5.27`) ❌ 过拟合 | 25.15% (-7.78 pp, `t=-5.21`) ❌ | 36.67% (-4.21 pp) ❌ | 21.22% |
| `M6d_M3_Plus_BGE_Proto_OOF`（+2 维语义原型） | 36.05% (-0.56 pp, `t=-1.42`) | 31.29% (-1.64 pp, `t=-1.84`) | **41.35%** (`+0.47 pp`, `t=+1.59`) | 25.50% |
| `M6e_M3_Plus_BGE_DeNum_OOF` / `M6f_Anon` | 30.14% / 30.55%（与原文 30.49% 一致） | 24.27% / 24.48% | 36.67% / 36.68% | 20.86% |
| *对照：`M5g_TFIDF` 独立 / `M6g_BGE` 独立* | **21.46%** (`t=9.51`) / **14.33%** (`t=6.39`) | 14.49% / 9.96% | 16.23% / 9.65% | 10.53% / 5.68% |

> **Colab 模型状态透明标注**：`M6_Qwen3_Embedding_0.6B`、`M6_BGE_M3` 与 `M7_Qwen3_4B_Instruct_2507` 语义特征当前处于 **`PENDING_USER_COLAB_EXECUTION`**；本地已实证测试的冻结 Embedding 为 24M 参数的 `BAAI/bge-small-zh-v1.5`（标记 `PRETRAINING_CONTAMINATION_RISK=TRUE`），且在简短公告摘要上其独立表现弱于字符级 `TF-IDF`（`14.33%` vs `21.46%`）。

### 2.2 二分类任务：`F3` 盈利持续性与 `F4` 下行基本面风险

| 模型 | `F3_Persist_Binary` ROC-AUC / PR-AUC / Brier | `F4_Downside_Risk` ROC-AUC / PR-AUC / Brier |
| :--- | :---: | :---: |
| `M3_FullNum_GBDT`（最强数值基线） | **0.6481 / 0.5611 / 0.2294** | **0.7678 / 0.6656 / 0.1836** |
| `M5_M3_Plus_TFIDF_OOF` | 0.6435 / 0.5563 / 0.2307 | 0.7663 / 0.6616 / **0.1835** |
| `M5b_M3_Plus_DeNum_TFIDF_OOF` | 0.6437 / 0.5561 / 0.2307 | 0.7663 / 0.6622 / **0.1835** |
| `M6b_M3_Plus_BGE_PCA16_OOF` | 0.6409 / 0.5501 / 0.2321 | 0.7648 / 0.6636 / 0.1841 |
| `M5g_TFIDF` 独立 / `M6g_BGE` 独立 | 0.5876 / 0.5655 | 0.6604 / 0.6387 |

---

## 三、F2：融合范式消融与年度稳定性审计

| 融合范式（在 `F1_NextQ_DeductNP` 与 `F2_Future2Q_DeductNP` 上） | `F1` Q-IC (`Δ vs M3`, NW `t`) | `F2` Q-IC (`Δ vs M3`, NW `t`) |
| :--- | :---: | :---: |
| `M3_FullNum_GBDT`（纯数值） | **36.61%** (Base) | **32.92%** (Base) |
| `M6b_M3_Plus_BGE_PCA16_OOF`（严格 OOF 残差学习） | 36.54% (-0.08 pp, `t=-0.12`, 14/23Q+) | 31.75% (-1.17 pp, `t=-1.30`) |
| **`F2_DirectFusion_BGE_PCA16`（直接拼接 N6 + PCA16）** | **36.52%** (-0.09 pp, `t=-0.37`) | **32.81%** (-0.11 pp, `t=-0.20`, 12/22Q+) |
| `F2_LateFusion_BGE`（内层 OOF 校准后期加权） | 34.61% (-2.01 pp, `t=-2.73`) | 30.20% (-2.73 pp, `t=-3.77`) |
| `F2_Leaky_InSample_Resid_TFIDF`（样本内残差对照） | 36.48% (-0.14 pp) | 32.47% (-0.45 pp) |

- **逐年稳定性（`f5_yearly_stability_f1_dev.csv`）**：在 `2016–2018` 年，强数值 `M3` 已高达 `36.9%–43.3%`，文本残差为负（`-0.78 / -1.22 / -0.02 pp`）；在 `2019–2021` 年，公告披露趋于详尽，`M5_TFIDF_OOF` 连续三年小幅领先 `M3`（`+0.24 / +0.75 / +0.32 pp`），但全 DEV 周期汇总仍未达统计显著。

---

## 四、F4：全部 12 项稳健性与安慰剂测试汇总（`F1_NextQ_DeductNP`）

| 安慰剂编号 | 扰动机制 | 独立文本 Q-IC (`NW t`) | 叠加于 `M3` 后的 `ΔIC` (`NW t`, `p`) | 审计结论 |
| :--- | :--- | :---: | :---: | :--- |
| `REF_Real_Text_TFIDF` | 真实未扰动业绩变动原因文本 | **+21.46%** (`+9.51`) | -0.39 pp (`-1.81`, `0.070`) | 独立强信号，但被强 `GBDT` 吸收 |
| `P1_SameIndQuarter_Mismatch` | 同行业同季度随机文本错配（10 种子） | **+0.39%** (`+0.23`) | -0.46 pp (`-2.31`, perm `p=0.40`) | **通过**（错配后独立信号归零） |
| `P2_SameCompany_Historical` | 同公司 `>=120` 天前历史文本替换 | **+0.64%** (`+0.28`) | -0.36 pp (`-1.41`) | **通过**（非静态公司固定效应） |
| `P3_Delayed_Timing_Note` | +1/+2 交易日延迟（对财报标签不变，收益率延迟见 T08-G3） | +21.46% | -0.39 pp | 收益执行延迟已于 G3 专项验证 |
| `P4_Entity_Anonymized` | 遮蔽公司名、股票代码与年份 | **+21.70%** (`+9.44`) | -0.33 pp (`-1.32`) | **通过**（非依赖公司身份记忆） |
| `P5_DeNumeric_PureSem` | 彻底移除所有数字、百分比、金额 | **+21.21%** (`+10.29`) | -0.39 pp (`-1.67`) | **通过**（独立信号为纯定性语义） |
| `P6_Numbers_Only` | 仅保留数字与单位，剥离文字叙述 | **+1.19%** (`+0.99`) | -0.11 pp (`-0.63`) | **通过**（绝非复读文本数字） |
| `P7_Shuffled_Syntax` | 文档内 2 字符块随机打乱（破坏语序） | +19.69% (`+9.80`) | -0.09 pp (`-0.49`) | 传统 TF-IDF 主要依赖词袋而非长句语序 |
| `P8_Length_Boilerplate` | 等长度通用免责声明模板 | **+2.11%** (`+1.21`) | -0.09 pp (`-1.09`) | **通过**（非文本长度伪影） |
| `P9_Forecast_NoText_Zero` | 纯结构化数值零文本对照 | 0.00% | 0.00 pp | 基线零点 |
| `P10_Label_Permutation` | 训练标签随机置换（10 种子零分布） | **+0.07%** (`+0.02`) | -0.57 pp (`-2.13`) | **通过**（零泄漏统计归零） |
| `P11_Stale_Text_Gt1Yr` | 同公司 `>365` 天前陈旧文本 | **+0.18%** (`+0.10`) | -0.22 pp (`-0.78`) | **通过**（须为当期增量披露） |
| `P12_High_Missingness_50pct` | 随机遮蔽 50% 文本缺失压力测试 | +13.77% (`+5.60`) | -0.00 pp (`-0.00`) | 缺失样本稳健退化至数值基线 |

---

## 五、对 TS-T08 核心问题的阶段性回答（Q1–Q3）
- **Q1（文本是否含结构化数字之外信息）**：独立看，文本纯定性语义（`P5`）携带显著的未来独立季度经营信息（`21.21%` vs `P6` 纯数字 `1.19%`）；但在已完整接入 50 维预告数字 + 18 项 PIT 财报 + 量价风格并采用非线性 `GBDT_d3` 建模后，**东方财富简短摘要文本的边际增量近乎被完全吸收**（仅现金流质量 `F2_OCF_Quality` 有未过 Holm 检验的 `+0.33–0.47 pp` 弱苗头）。
- **Q2（现代 Embedding / LLM 是否超越传统 NLP）**：本地 24M `bge-small-zh-v1.5` 在经营预测上**未超越**传统字符 TF-IDF，且不压缩时严重过拟合；Colab 大模型（`Qwen3-Embedding-0.6B / bge-m3 / Qwen3-4B`）须待用户运行回传后验证，且未来真正的突破口可能不在 150 字东方财富摘要，而在**巨潮完整 PDF 正文（管理层讨论与风险提示）**。
- **Q3（语义信息能否预测未来真实经营）**：能独立预测（`14%–22%` RankIC，经全部 12 项安慰剂验证非伪信号），但尚不足以显著抬升 `GBDT_d3 (N6)` 的基本面预测上限。
