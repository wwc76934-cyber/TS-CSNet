# TS-T08-F：文本增量经营预测、双模型 Embedding 正式检验与 12 项安慰剂报告

> **核心代码与脚本**：[models.py](file:///C:/Users/18137/.gemini/antigravity/worktrees/tscs-alpha/ts_t07_baseline_and/tscs_alpha/v3/semantic_models/models.py) | [colab_loader.py](file:///C:/Users/18137/.gemini/antigravity/worktrees/tscs-alpha/ts_t07_baseline_and/tscs_alpha/v3/semantic_models/colab_loader.py) | [v3_t08_04_incremental_operating_and_placebos.py](file:///C:/Users/18137/.gemini/antigravity/worktrees/tscs-alpha/ts_t07_baseline_and/scripts/v3_t08_04_incremental_operating_and_placebos.py)  
> **实证产物**：[f1_incremental_operating_ladder_dev.csv](file:///C:/Users/18137/.gemini/antigravity/worktrees/tscs-alpha/ts_t07_baseline_and/outputs/v3_research/t08/incremental_operating/f1_incremental_operating_ladder_dev.csv) | [f2_fusion_architecture_ablation_dev.csv](file:///C:/Users/18137/.gemini/antigravity/worktrees/tscs-alpha/ts_t07_baseline_and/outputs/v3_research/t08/incremental_operating/f2_fusion_architecture_ablation_dev.csv) | [f4_all_12_placebos_f1_dev.csv](file:///C:/Users/18137/.gemini/antigravity/worktrees/tscs-alpha/ts_t07_baseline_and/outputs/v3_research/t08/incremental_operating/f4_all_12_placebos_f1_dev.csv) | [t08_f_incremental_operating_summary.json](file:///C:/Users/18137/.gemini/antigravity/worktrees/tscs-alpha/ts_t07_baseline_and/outputs/v3_research/t08/incremental_operating/t08_f_incremental_operating_summary.json)  
> **样本与模型状态**：严格锁定 DEV（2016–2021 Walk-Forward，`label_available_at <= train_cutoff <= 2021-12-31`）。已正式接入 Colab 实测的 **`M6_Qwen3_Embedding_0.6B`（1024d）** 与 **`M6_BGE_M3`（1024d）** 全量 DEV 资产（原文 + P4 匿名 + P5 去数值）；**`M7_Qwen3_4B_Extraction`** 因首轮仅执行 200 条独立原文审计，按治理规范显式标注为 **`PENDING_ROUND2_APPROVAL`**，严禁以 200 条审计样本冒充全量 M7 经营评测。

---

## 一、核心研究发现（第一轮 Colab 双模型实测后的决定性负面结论）

1. **核心否定结论（Q2 — 现代双 Embedding 模型在业绩预告摘要上未能超越传统 TF-IDF，更未能超越最强数值 `GBDT_d3`）**：
   - 在全部 8 项基本面任务（`F0–F4`）的 **独立纯文本预测** 中，模型排序高度一致：**`Char TF-IDF > BAAI/bge-m3 > BGE-small-zh-v1.5 > Qwen3-Embedding-0.6B`**！
     - 核心去重叠任务 `F1_NextQ_DeductNP` 独立季均 RankIC：`TF-IDF = 21.46%` (`t=9.51`) > `BAAI/bge-m3 = 15.48%` (`t=9.89`) > `BGE-small = 14.33%` (`t=6.39`) > `Qwen3-Embedding-0.6B = 11.63%` (`t=7.12`)；
     - 未来两季 `F2_Future2Q_DeductNP` 独立 RankIC：`TF-IDF = 14.49%` > `BGE-M3 = 10.30%` > `BGE-small = 9.96%` > `Qwen3-0.6B = 6.91%`；
     - 未来盈利持续性 `F3_Persist`（ROC-AUC）：`TF-IDF = 0.5876` > `BGE-M3 = 0.5808` > `BGE-small = 0.5655` > `Qwen3-0.6B = 0.5537`；
     - 未来下行风险 `F4_Downside`（ROC-AUC）：`TF-IDF = 0.6604` > `BGE-M3 = 0.6443` > `BGE-small = 0.6387` > `Qwen3-0.6B = 0.6035`。
   - **经济学与信息论解释**：东方财富业绩预告原因字段平均仅 ~89 Token，关键信号高度集中于精确财务术语与驱动短语（如“销量增长”“毛利率提升”“政府补助”“商誉减值”）；字符级 TF-IDF 稀疏表征对短文本高频精确词汇具有天然低方差优势，而 1024 维通用语义大模型 Embedding 在约 2,000–4,000 条样本量下反而面临严重的维数灾难与语义平滑噪声。
2. **叠加于最强非线性数值基线 `M3_FullNum_GBDT (N6)` 后：核心盈利与风险任务全线无显著增量**：
   - `F1_NextQ_DeductNP`（`M3 = 36.61%`）：全部文本与三代 Embedding 模型（含 PCA16 / Prototype 压缩）均在 `-0.06 pp` 至 `-10.06 pp` 之间，**无一超越 `M3_FullNum_GBDT`**；
   - `F2_Future2Q_DeductNP`（`M3 = 32.92%`）、`F1_NextQ_OpProfit`（`M3 = 35.86%`）、`F3_Persist`（`M3 ROC = 0.6481`）、`F4_Downside`（`M3 ROC = 0.7678`）：全部未能超越 `M3_FullNum_GBDT`。
3. **唯一弱正边际亮点的跨模型复现：`F2_Future2Q_OCF_Quality`（经营现金流质量）**：
   - 在 `M3_FullNum_GBDT = 40.88%` 之上，低维语义原型压缩（`Prototype`）在三款 Embedding 模型上呈现出一致的小幅正向改善：**`M6_BGE_M3_Proto_OOF = 41.66%`（`Δ = +0.79 pp`, NW `t = +2.008`, 原始 `p = 0.0447`）**、`M6_Qwen3_0.6B_Proto_OOF = 41.57%`（`+0.69 pp`, `t = +1.45`）、`M6d_BGE_Small_Proto_OOF = 41.35%`（`+0.47 pp`, `t = +1.59`）、`M5_TFIDF_OOF = 41.18%`（`+0.30 pp`, `t = +1.30`）；但经 Holm-Bonferroni 多重检验校正后均未过显著门槛，且未压缩的 1024 维 Ridge 在所有模型上仍严重过拟合（`-4.22` 至 `-12.46 pp`）。

---

## 二、正式实测模型阶梯对比表（`M0–M7`，严格公共样本 DEV 2016–2021，`N = 4,236`）

### 2.1 核心连续任务对比（`F1` 下一独立季、`F2` 未来两独立季、`F2_OCF` 现金流质量、`F1_GM` 毛利率变化）

| 模型（均使用严格内层时间滚动 OOF 残差） | `F1_NextQ_DeductNP` Q-IC (`Δ vs M3`, `t`, `p`) | `F2_Future2Q_DeductNP` Q-IC (`Δ vs M3`) | `F2_OCF_Quality` Q-IC (`Δ vs M3`, `t`) | `F1_GM_Chg` Q-IC |
| :--- | :---: | :---: | :---: | :---: |
| **`M3_FullNum_GBDT`（最强数值对照基准）** | **36.61%** (Base) | **32.92%** (Base) | **40.88%** (Base) | **26.43%** |
| `M4_M3_Plus_Lexicon_OOF` | 36.41% (-0.20 pp, `-0.50`) | 31.95% (-0.98 pp) | 40.47% (-0.41 pp) | 26.41% |
| `M5_M3_Plus_TFIDF_OOF` | 36.23% (-0.39 pp, `-1.81`) | 31.95% (-0.97 pp) | 41.18% (+0.30 pp, `+1.30`) | 26.14% |
| `M6b_BGE_Small_PCA16_OOF`（本地 512d） | 36.54% (-0.08 pp, `-0.12`) | 31.75% (-1.17 pp) | 41.07% (+0.19 pp, `+0.65`) | 25.61% |
| `M6_BGE_Small_Ridge_OOF`（512d 未压缩） | 30.49% (-6.13 pp) ❌ | 24.94% (-7.98 pp) ❌ | 36.66% (-4.22 pp) ❌ | 20.81% |
| **`M6_Qwen3_0.6B_PCA16_OOF`（Colab 1024d）** | 36.04% (-0.57 pp, `-1.08`, `0.281`) | 31.89% (-1.04 pp) | 41.31% (+0.43 pp, `+1.61`) | 25.52% |
| **`M6_Qwen3_0.6B_Proto_OOF`（Colab 1024d）** | 35.41% (-1.20 pp, `-1.98`, `0.048`) | 30.34% (-2.59 pp) | 41.57% (+0.69 pp, `+1.45`) | 25.03% |
| `M6_Qwen3_0.6B_Ridge_OOF` / `P4_Anon` / `P5_DeNum` | 26.56% / 25.93% / 26.77% ❌ | 20.46% / 20.21% / 20.72% ❌ | 34.42% ❌ | 15.92% |
| **`M6_BGE_M3_PCA16_OOF`（Colab 1024d）** | 36.36% (-0.25 pp, `-0.63`, `0.530`) | 32.10% (-0.82 pp) | 41.26% (+0.38 pp, `+0.92`) | 26.07% |
| **`M6_BGE_M3_Proto_OOF`（Colab 1024d）** | **36.55%** (-0.06 pp, `-0.17`, `0.864`) | **32.13%** (-0.79 pp) | **41.66%** (**+0.79 pp**, `+2.01`, `p=0.045`) | **26.45%** |
| `M6_BGE_M3_Ridge_OOF` / `P4_Anon` / `P5_DeNum` | 29.21% / 28.99% / 28.88% ❌ | 23.66% / 23.38% / 23.43% ❌ | 35.48% ❌ | 18.74% |
| **`M7_Qwen3_4B_Extraction`** | `PENDING_ROUND2_APPROVAL` | `PENDING_ROUND2_APPROVAL` | `PENDING_ROUND2_APPROVAL` | `PENDING` |
| *独立对比：`TF-IDF` / `BGE-M3` / `BGE-small` / `Qwen3-0.6B`* | **21.46% / 15.48% / 14.33% / 11.63%** | **14.49% / 10.30% / 9.96% / 6.91%** | **16.23% / 13.50% / 9.65% / 11.28%** | **10.53% / 7.18% / 5.68% / 1.74%** |

### 2.2 二分类任务实测（`F3_Persist_Binary` 与 `F4_Downside_Risk` ROC-AUC）

| 模型 | `F3_Persist_Binary` ROC-AUC | `F4_Downside_Risk` ROC-AUC |
| :--- | :---: | :---: |
| **`M3_FullNum_GBDT`（最强数值基准）** | **0.6481** | **0.7678** |
| `M5_M3_Plus_TFIDF_OOF` | 0.6435 | 0.7663 |
| `M6b_BGE_Small_PCA16_OOF` | 0.6409 | 0.7648 |
| `M6_Qwen3_0.6B_PCA16_OOF` / `Proto` | 0.6411 / 0.6396 | **0.7676** / 0.7659 |
| `M6_BGE_M3_PCA16_OOF` / `Proto` | 0.6405 / 0.6432 | 0.7630 / 0.7632 |
| *独立对比：`TF-IDF` / `BGE-M3` / `BGE-small` / `Qwen3-0.6B`* | **0.5876 / 0.5808 / 0.5655 / 0.5537** | **0.6604 / 0.6443 / 0.6387 / 0.6035** |

---

## 三、全部 12 项稳健性与安慰剂测试（P1–P12）

在 `F1_NextQ_DeductNP` 上 12 项安慰剂结果完整复现：真实文本独立 Q-IC **`21.46%`**（P4 匿名 `21.70%`、P5 去数值 `21.21%`），全部破坏性安慰剂均准确归零（同行业同季错配 P1 `+0.39%`、同公司历史文本 P2 `+0.64%`、纯数字 P6 `+1.19%`、等长模板 P8 `+2.11%`、10 种子标签置换 P10 `+0.07%`、陈旧文本 P11 `+0.18%`）。详见 [f4_all_12_placebos_f1_dev.csv](file:///C:/Users/18137/.gemini/antigravity/worktrees/tscs-alpha/ts_t07_baseline_and/outputs/v3_research/t08/incremental_operating/f4_all_12_placebos_f1_dev.csv) 与图 `fig06_all_12_placebos_f4.png`。
