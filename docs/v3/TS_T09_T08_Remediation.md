# TS-CSNet V3.0 — TS-T09-A：TS-T08 研究缺陷独立复核与完整修复报告

> **验收范围**：TS-T09-A1（风险标签成熟时间泄漏）、A2（同样本基准与并列安全指标）、A3（282 篇风险研究独立复算与 2018 年集中度审计）、A4（组合风险处理语义与旧 G5 权重恢复漏洞修复）。  
> **执行脚本**：[scripts/v3_t09_01_remediate_t08_risk_and_g5.py](../../scripts/v3_t09_01_remediate_t08_risk_and_g5.py)  
> **核心代码修改**：[tscs_alpha/v3/portfolio/constraints.py](../../tscs_alpha/v3/portfolio/constraints.py)、[tscs_alpha/v3/portfolio/turnover_opt.py](../../tscs_alpha/v3/portfolio/turnover_opt.py)、[tscs_alpha/v3/risk_events/\_\_init\_\_.py](../../tscs_alpha/v3/risk_events/__init__.py)、[tscs_alpha/v3/risk_evaluation/\_\_init\_\_.py](../../tscs_alpha/v3/risk_evaluation/__init__.py)  
> **机读结果目录**：[outputs/v3_research/t09/remediation/](../../outputs/v3_research/t09/remediation/)

---

## 一、A1：风险标签成熟时间泄漏修复

### 1.1 根因定位
原 `scripts/v3_t08_10_eval_risk_embeddings_and_llm.py` 在滚动训练折中仅采用 `pub_year < test_year` 过滤训练样本，未校验 20 交易日超额收益（`ex_20d`）及首次可卖出后 20 交易日可规避收益（`avoidable_ex_20d`）是否在 `test_year - 1` 年末（`YYYY-12-31`）前已经真实成熟。年末 12 月发布的风险公告及跨年一字跌停/停牌锁仓事件，其标签实际在次年 1—2 月才可观测，构成轻度跨年标签泄漏。

### 1.2 精确交易日历修复实现
在 [tscs_alpha/v3/risk_events/\_\_init\_\_.py](../../tscs_alpha/v3/risk_events/__init__.py) 中建立 `compute_exact_label_maturity` 与 `strict_mature_train_mask`，严禁自然日近似，严格依据中证 500 交易日历索引计算：
- `label_available_at_ex20d = cal[t0 + 20]`
- `label_available_at_avoid20d = cal[t_first_sell + 20]`（精确反映停牌/连续跌停导致的锁仓延迟）
- 任何训练折 `yr` 强制执行 `label_available_at <= f"{yr-1}-12-31"`。

### 1.3 泄漏样本逐年审计结果（[a1_label_maturity_leak_audit.csv](../../outputs/v3_research/t09/remediation/a1_label_maturity_leak_audit.csv)）

| 样本范围 | 测试年份 | 训练截止日 | 旧训练样本 (`ex_20d`) | 修复后成熟样本 | 排除跨年泄漏 (`ex_20d`) | 排除跨年泄漏 (`avoid_20d`) | 其中额外锁仓延迟泄漏 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| All DEV (4,256) | 2016 | 2015-12-31 | 1,708 | 1,664 | 44 | 44 | 0 |
| All DEV (4,256) | 2017 | 2016-12-31 | 2,012 | 1,993 | 19 | 19 | 0 |
| All DEV (4,256) | 2018 | 2017-12-31 | 2,251 | 2,237 | 14 | 15 | 1 |
| All DEV (4,256) | 2019 | 2018-12-31 | 2,650 | 2,629 | 21 | 21 | 0 |
| All DEV (4,256) | 2020 | 2019-12-31 | 3,071 | 3,050 | 21 | 21 | 0 |
| All DEV (4,256) | 2021 | 2020-12-31 | 3,603 | 3,552 | 51 | 51 | 0 |
| Matched 282 PDFs | 2016–2021 合计 | — | — | — | **13**（2016–2019 分别 4/4/4/1） | **13** | 0 |

---

## 二、A2 与 A3：同样本对齐、并列安全指标与 Matched-282 独立复算

### 2.1 修复旧口径两大缺陷
1. **同样本对齐**：原脚本对规则基准固定在 `2016–2021` 评估，而 Embedding 滚动训练在 `min_train` 阈值下覆盖年份可能不同；本次强制统一 `2016–2021` 评估区间与共同有效样本 ID，完整落盘于 [a2_common_sample_ids.csv](../../outputs/v3_research/t09/remediation/a2_common_sample_ids.csv)（精确 **`N = 140` 条事件、覆盖 `72` 只股票**，`Ex20 <= -15%` 正例 **`39`** 条，`Avoidable20 <= -15%` 正例 **`36`** 条）。
2. **修复并列分数 AUC 偏差**：原 `np.argsort(-s, kind="mergesort")` 对离散规则分数（大量并列）依赖输入排列顺序。在 `Rule_Title_Novelty` (`Ex20_Tail15`) 上，旧 `mergesort` 算出 `0.5976`，而修复后的精确 Mann-Whitney U 并列安全 ROC-AUC 为 **`0.6109`**（旧算法产生 **`-0.0133`** 系统性偏差）。

### 2.2 独立复算核心指标（统一 2016–2021，严格成熟截止 + 并列安全）

完整数据见 [a3_recomputed_matched282_metrics.csv](../../outputs/v3_research/t09/remediation/a3_recomputed_matched282_metrics.csv) 与 [a3_paired_auc_comparisons.csv](../../outputs/v3_research/t09/remediation/a3_paired_auc_comparisons.csv)：

| 目标 | 模型 | N (正例) | ROC-AUC | 公司聚类 95% CI | PR-AUC | Top-20% Precision |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| `Ex20 <= -15%` | `Rule_Title_Novelty` | 140 (39) | 0.6109 | [0.4913, 0.7044] | 0.3580 | 0.2786 |
| `Ex20 <= -15%` | `Rule_PDF_Enriched` | 140 (39) | 0.4590 | [0.3640, 0.5963] | 0.2678 | 0.2500 |
| `Ex20 <= -15%` | `Qwen3_Emb_0.6B_Title` | 140 (39) | 0.5864 | [0.4855, 0.7478] | 0.3882 | 0.4286 |
| `Ex20 <= -15%` | `Qwen3_Emb_0.6B_Body` | 140 (39) | 0.6733 | [0.5215, 0.7528] | 0.4348 | 0.5714 |
| `Ex20 <= -15%` | `Qwen3_Emb_0.6B_Title_Body` | 140 (39) | **0.6875** | [0.5459, 0.7748] | **0.4482** | 0.5357 |
| `Ex20 <= -15%` | `BGE_M3_Title` | 140 (39) | 0.5689 | [0.4589, 0.6611] | 0.3678 | 0.3839 |
| `Ex20 <= -15%` | `BGE_M3_Title_Body` | 140 (39) | 0.6446 | [0.5095, 0.7283] | 0.4033 | 0.4643 |
| `Avoidable20 <= -15%` | `Rule_Title_Novelty` | 140 (36) | 0.6094 | [0.4624, 0.7066] | 0.3393 | 0.2429 |
| `Avoidable20 <= -15%` | `Qwen3_Emb_0.6B_Title` | 140 (36) | 0.6374 | [0.4962, 0.7209] | 0.3864 | 0.4643 |
| `Avoidable20 <= -15%` | `Qwen3_Emb_0.6B_Title_Body` | 140 (36) | 0.6343 | [0.4116, 0.7288] | 0.4041 | 0.4643 |
| `Avoidable20 <= -15%` | `BGE_M3_Title` | 140 (36) | 0.5317 | [0.3821, 0.6155] | 0.3355 | 0.3929 |
| `Avoidable20 <= -15%` | `BGE_M3_Title_Body` | 140 (36) | **0.6424** | [0.3963, 0.7356] | **0.4159** | 0.4643 |

> **关键统计发现（严禁仅凭点估计宣称显著！）**：
> 1. **配对差异全部统计不显著**：`Qwen3 Title+Body vs Title` 在 `Ex20` 上 ΔAUC = `+0.1010`，但公司聚类 95% CI 为 **`[-0.1174, +0.2226]`（`p = 0.414`）**，3 个月时间块 Bootstrap `p = 0.612`；在主目标 `Avoidable20` 上 ΔAUC 仅为 **`-0.0031`（`p = 0.850`）**。`BGE-M3 Title+Body vs Title` 在 `Avoidable20` 上 ΔAUC = `+0.1107`，但公司聚类 95% CI 为 `[-0.1019, +0.2024]`（`p = 0.264`）。
> 2. **2018 年极端集中度与 LOYO 脆弱性**：140 条样本中 **55 条（39.3%）**、39 条 Ex20 尾部损失中 **20 条（51.3%）**、36 条 Avoidable20 尾部损失中 **21 条（58.3%）** 集中于 2018 年，且 2021 年正例数为 0。剔除 2018 年后（[a3_yearly_and_loyo_stability.csv](../../outputs/v3_research/t09/remediation/a3_yearly_and_loyo_stability.csv)），`Avoidable20` 上 `Rule_Title_Novelty` 从 `0.6094` 跌至 **`0.4824`**，`BGE_M3_Title_Body` 从 `0.6424` 跌至 **`0.4952`**，`Qwen3_Emb_0.6B_Title_Body` 从 `0.6343` 跌至 **`0.5505`**。
> 3. **重复事件聚类与功效不足**：同公司重复事件占比 **62.86%**，单向随机效应组内相关系数 **`ICC = 0.1736`**（设计效应 `1.154`，有效独立样本仅 **`121.3`** 条）。在 39 正例 / 101 负例下，80% 检验功效的最小可检测效应 **`MDE = 0.1536` ROC-AUC**——原 282 篇 PDF 样本量严重不足，必须在 TS-T09-C 扩大至全量 DEV 风险 PDF 语料后再下结论。

---

## 三、A4：组合风控语义漏洞复核与 6 种显式模式修复

### 3.1 旧 `G5` 权重恢复漏洞精确复现
独立检查 `tscs_alpha/v3/portfolio/turnover_opt.py` 证实：旧 `G5` 通过 `custom_hook` 仅在初始倾斜阶段将风险股 `keep_mask[j]` 置为 `False`，但 `active_or_held`（优化可行域掩码）未移除这些股票，随后：
1. `project_industry_and_box_simplex`（行业投影）为满足行业下限重新向风险股分配正权重；
2. `apply_portfolio_beta_control`（Beta 硬约束 QP）在 `ub` 中允许风险股取正权重；
3. `NTR`（相对 20% 免交易带）对已持有风险股保留 20% 惯性残余权重。

**精确复现漏洞量化**：
- 在 WF `2016–2021` 的 **`901`** 个触发风险规则的股票-调仓日组合中，旧 `G5` 有 **`601`** 个最终目标权重 `> 0`、**`86`** 个 `> 10bp`，最大目标权重高达 **`1.5413%`**（与独立评审记录的 ~599 / 86 / 1.54% 高度吻合）。
- 在全 DEV `2013–2021` 的 **`1,432`** 个触发组合中，旧 `G5` 有 **`998`** 个目标权重 `> 0`、**`109`** 个 `> 10bp`，最大目标权重 **`1.5408%`**。

### 3.2 修复架构与约束优先级
保留旧 `custom_hook` 完整不变以供历史 `P1` 复现，新增显式 `risk_policy_hook` 与每步约束冲突日志，并确立严格约束优先级：
1. **硬风险上限/剔除（`ub_override` / `eff_eligible`）**：`HARD_EXCLUDE` / `FORCED_EXIT_WHEN_TRADABLE` 在行业投影、Beta QP、NTR 与后置断言中强制保持 **`w_target == 0.0`**，绝不静默恢复；
2. **单股上限与单形约束**（`sum(w) == 1.0`, `0 <= w <= ub`）；
3. **行业偏离上限（`±1.5%`）**（若因行业内风险剔除导致行业最大可分配上限低于 `W_b - 1.5%`，自动记录 `INDUSTRY_MIN_CAP_CONFLICT_WITH_RISK_UB` 冲突而非违背风险禁止）；
4. **Ex-Ante Beta 约束（`[0.95, 1.05]`）**（冲突时记录日志并采用可行域内回退）；
5. **真实交易锁仓**：目标权重归零后，仅由 `run_v2_backtest` 的 `can_sell_open` 决定能否实际卖出，一字跌停/停牌仓位如实记录为 `Locked_Unsellable_Hold`。

### 3.3 6 种显式风控模式对照结果（[a4_portfolio_risk_semantics_comparison.csv](../../outputs/v3_research/t09/remediation/a4_portfolio_risk_semantics_comparison.csv)）

| 区间 | 方案 / 模式 | 年化净超额 | IR | 相对最大回撤 | 单边换手 | 触发对数 | 目标 `w>0` | 目标 `>10bp` | 最大目标权重 | 实盘 `w>0` | 其中不可卖锁仓 |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| WF 16–21 | `P0_B0_Prime_Frozen` | 5.477% | 1.1806 | -6.68% | 4.261x | 0 | 0 | 0 | 0.000% | 0 | 0 |
| WF 16–21 | `P1_Legacy_T08_G5_Buggy` | 5.910% | 1.2769 | -6.28% | 4.340x | 901 | **601** | **86** | **1.541%** | 601 | 0 |
| WF 16–21 | `A4_SOFT_PENALTY_50pct` | 5.642% | 1.2166 | -6.54% | 4.276x | 901 | 611 | 200 | 1.924% | 610 | 0 |
| WF 16–21 | `A4_NO_NEW_BUY` | 5.633% | 1.2143 | -6.68% | 4.260x | 901 | 555 | 225 | 2.218% | 557 | 2 |
| WF 16–21 | `A4_NO_WEIGHT_INCREASE` | 5.771% | 1.2443 | -6.58% | 4.275x | 901 | 554 | 152 | 2.083% | 556 | 2 |
| WF 16–21 | `A4_GRADUAL_EXIT_50pct` | 6.022% | 1.2999 | -6.17% | 4.339x | 901 | 135 | 75 | 1.133% | 160 | 25 |
| WF 16–21 | **`A4_HARD_EXCLUDE`** | **6.099%** | **1.3203** | **-5.94%** | 4.423x | 901 | **0** | **0** | **0.000%** | 34 | **34** |
| WF 16–21 | **`A4_FORCED_EXIT_WHEN_TRADABLE`** | **6.099%** | **1.3203** | **-5.94%** | 4.423x | 901 | **0** | **0** | **0.000%** | 34 | **34** |
| DEV 13–21 | `P0_B0_Prime_Frozen` | 6.539% | 1.4660 | -8.40% | 4.121x | 0 | 0 | 0 | 0.000% | 0 | 0 |
| DEV 13–21 | `P1_Legacy_T08_G5_Buggy` | 6.768% | 1.5212 | -8.29% | 4.199x | 1,432 | **998** | **109** | **1.541%** | 997 | 0 |
| DEV 13–21 | `A4_NO_NEW_BUY` | 6.497% | 1.4573 | -8.42% | 4.077x | 1,432 | 920 | 429 | 2.219% | 928 | 8 |
| DEV 13–21 | **`A4_HARD_EXCLUDE`** | **7.044%** | **1.5759** | **-7.79%** | 4.242x | 1,432 | **0** | **0** | **0.000%** | 57 | **57** |

### 3.4 关键机制结论
1. **彻底消除语义漏洞**：`A4_HARD_EXCLUDE` 与 `A4_FORCED_EXIT_WHEN_TRADABLE` 在 901 / 1,432 个触发对中实现 **100% 零目标权重**（`Max_Target_W = 0.000%`），实际剩余的 34 / 57 个正持仓全部为真实跌停/停牌导致的不可卖出锁仓（`Locked_Unsellable_Hold == Actual_Exec_Pos`），零约束违规静默恢复。
2. **修复后经济增益反而扩大，且机制清晰**：严格剔除将 WF `2016–2021` 净超额提升至 **`6.099%`（+62.2 bps vs `B0_Prime`）**、`IR` 提升至 **`1.3203`（+0.1397）**；对比 `NO_NEW_BUY`（DEV 净超额 `6.497%` 略低于 `B0_Prime` 的 `6.539%`）可知，**真正贡献风险规避价值的是对已持有风险股的主动退出（`GRADUAL_EXIT` / `HARD_EXCLUDE`），而非仅仅禁止新买入**。该发现在后续 `TS-T09-H` 中将接受 11 项安慰剂与归因严格检验。
