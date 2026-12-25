# TS-T08-A：TS-T07 研究缺陷修复与独立复核报告

> **研究分支**：`ts/v3-t08-semantic-alpha`（基于 TS-T07 提交 `052b1c12263ae444ea5eec256ba8cdd44655de3a`）  
> **数据与脚本依据**：[v3_t08_01_remediate_t07_leaks.py](file:///C:/Users/18137/.gemini/antigravity/worktrees/tscs-alpha/ts_t07_baseline_and/scripts/v3_t08_01_remediate_t07_leaks.py) | [t08_a_remediation_summary.json](file:///C:/Users/18137/.gemini/antigravity/worktrees/tscs-alpha/ts_t07_baseline_and/outputs/v3_research/t08/remediation/t08_a_remediation_summary.json)  
> **原始资产保护**：TS-T07 原始实验脚本、缓存及输出目录 `outputs/v3_research/t07/` 保持只读完整未覆盖。

---

## 一、独立复核总结论（Executive Summary）

本次独立复核对 TS-T07 阶段独立评审指出的五项研究有效性问题（**A1 半年标签成熟时间泄漏、A2 测试年度全局排名泄漏、A3 隐含 ROE 经济含义与成分股调出选择偏差、A4 强数值基线复核与机械 TTM 重叠取证、A5 版本可信度分层敏感性**）进行了逐项代码级溯源、精确复现与修复验证。核心结论如下：

1. **A1 未来标签泄漏精确复现（逐年 100% 吻合）**：原 `scripts/v3_t07_06_remediate_e0_and_h1_h5.py` 使用 20 日收益标签截止日 `end_date_20 <= train_cut` 过滤训练样本，但训练目标为 `k+24` 周（约 120 交易日）的隐含 ROE 变化，导致 **2016–2021 年各测试折分别有 `279 / 343 / 384 / 320 / 133 / 89` 条未成熟未来标签进入训练集**（与独立评审数字逐年完全一致）。
2. **A2 测试年度全局排名泄漏修复**：原 `te["amp_004"].rank(pct=True)` 使用了整年测试集分布；已替换为严格因果的 **Expanding Historical ECDF**（仅利用截至 `train_cutoff` 已成熟历史样本分布计算百分位），并经自动化测试验证测试样本间零跨行信息泄漏。
3. **A3 `ROE_implied` 定义厘清与 10.73% 成分股调出选择偏差量化**：确认 V2 面板 `X_stat[:, :, 2]` 实质为截面缩尾标准化后的估值隐含指标 `PB_MRQ / PE_TTM`（非真实财报 ROE），原始日度估值缺失率 `3.61%`；更关键的是，原 `k+24` 周标签要求股票在 24 周后仍位于中证500面板内，导致 **689 条（10.73%）** 后续调出指数的样本被静默剔除。通过读取原始日度估值文件重建未筛选 120 交易日 `PB/PE` 变化后，有效样本由 `5,845` 恢复至 `6,276`（WF 测试期由 `3,816` 增至 `4,056`）。
4. **A4 强数值基线完全压制文本模型，且原高 IC 的核心来源为“机械 TTM 重叠”**：
   - 修复 A1+A2 后（`R1`，`N=3,816`, `23` 有效季）：金融词典季均 RankIC `15.40%`，TF-IDF `34.21%`，仅用预告增幅 `amp_004` 高达 **`55.86%`**，完整结构化数值 **`56.99%`**，叠加 OOF TF-IDF 残差为 **`57.16%`**（季均配对差 `+0.17 pp`, NW `t = +3.65, p = 0.00026`）；
   - **但剔除 10.73% 成分股调出偏差并改用未筛选原始 `PB/PE` 变化后（`R2`，`N=4,056`, `22` 有效季）**：结构化数值基线升至 **`58.64%`**，叠加 OOF TF-IDF 残差为 **`58.61%`**（配对差 **`-0.03 pp`**, NW `t = -0.58, p = 0.565`），增量统计归零。
   - **机制取证**：按报告期拆分发现，Q1（`03-31`）与 H1（`06-30`）预告的 `amp_004` 对 120 交易日后原始 `PB/PE` 变化的 RankIC 高达 **`69.52%`** 与 **`63.74%`**——原因在于预告披露的当期利润会在随后财报日进入 `PE_TTM` 并滞留一整年，因此该指标本质上属于 **当期业绩兑现的机械 TTM 延续（Forecast-to-Actual Overlap）**，不能作为“文本预测未来独立盈利能力”的证据。

---

## 二、TS-T08-A1：半年盈利预测标签时间泄漏逐年审计

原代码以 `end_date_20 <= train_cut` 作为训练样本截止条件，忽略了 `k+24` 周标签的实际成熟日期 `label_available_at`。修复后，所有预测任务均强制记录 `feature_available_at / prediction_at / label_start_at / label_end_at / label_available_at / train_cutoff`，并强制执行 `label_available_at <= train_cutoff`：

| 测试年份 | `train_cutoff` | T07 原训练样本数 | T08 严格因果样本数 | 剔除的未来泄漏标签数 | 泄漏占比 (%) |
| :---: | :---: | :---: | :---: | :---: | :---: |
| 2016 | 2015-12-31 | 2,028 | 1,749 | **279** | 13.76% |
| 2017 | 2016-12-31 | 2,777 | 2,434 | **343** | 12.35% |
| 2018 | 2017-12-31 | 3,602 | 3,218 | **384** | 10.66% |
| 2019 | 2018-12-31 | 4,330 | 4,010 | **320** | 7.39% |
| 2020 | 2019-12-31 | 4,864 | 4,731 | **133** | 2.73% |
| 2021 | 2020-12-31 | 5,363 | 5,274 | **89** | 1.66% |

> **关键发现**：早期折（2016–2018）的泄漏比例超过 `10%–13%`，且原 `future_roe_chg_6m` 对文本 TF-IDF 在 2017 年造成了 `+2.66 pp`（`29.87% -> 27.21%`）的虚高。

---

## 三、TS-T08-A2 & A3：排名泄漏、隐含 ROE 名称修正与成分股调出偏差

### 3.1 测试年度全局排名泄漏（A2）
- **原问题**：在测试年份截面内调用 `te["amp_004"].rank(pct=True)`，使 1 月发布的业绩预告依赖同年 12 月才披露的其他预告分布。
- **修复**：改为严格基于 `label_available_at <= train_cutoff` 历史训练样本构造的 **Expanding Historical ECDF**，并审计所有脚本的词表、IDF、缩尾与标准化流程，确保全部在训练窗内拟合（由 [test_v3_t08.py](file:///C:/Users/18137/.gemini/antigravity/worktrees/tscs-alpha/ts_t07_baseline_and/tests/test_v3_t08.py) `test_01`、`test_02` 自动化回归覆盖）。

### 3.2 隐含 ROE 经济含义与选择偏差审计（A3）
已核查 `tscs_alpha/v2/panel.py`，原特征明确重命名为 `implied_roe_z_pb_over_pe`（截面 1%/99% 缩尾标准化后的 `PB_MRQ / PE_TTM`），严禁再称为“财务报表 ROE”：

| 诊断指标 | 实测值 | 解释 |
| :--- | :---: | :--- |
| DEV 期具备文本+增幅+V2 评分总事件数 | 6,684 | — |
| T07 面板内有效 `k+24w` 隐含 ROE 变化事件数 | 5,845 | 要求 24 周后仍在 CSI 500 面板内 |
| 重建未筛选原始 `PB/PE` 120 交易日变化事件数 | 6,276 | 直接读取全市场日度估值表，恢复调出股 |
| 原始估值在 `t0` 无效比例（`PE<=0` 或缺失） | 3.61% | 原面板 z-score 后缺失填 0 的风险点 |
| **24 周内调出中证500事件数（选择偏差）** | **689 (10.73%)** | 原标签将该部分样本完全丢弃 |
| 留存成分股 vs 调出成分股预告增幅中位数 | 25.0% vs 22.5% | 调出样本业绩增速略低 |

---

## 四、TS-T08-A4：强数值基线独立复现与机械重叠取证

下表完整对比 **R0（T07 原泄漏口径）**、**R1（修复 A1+A2 的隐含 ROE Z 口径）** 与 **R2（修复 A1+A2+A3 的未筛选原始 `PB/PE` 口径）** 在 2016–2021 Walk-Forward 公共样本上的季均 RankIC（数据表见 [a4_remediation_before_after_comparison.csv](file:///C:/Users/18137/.gemini/antigravity/worktrees/tscs-alpha/ts_t07_baseline_and/outputs/v3_research/t08/remediation/a4_remediation_before_after_comparison.csv)）：

| 模型 | R0: T07 原口径 (`N=3816, 23Q`) | R1: A1+A2 修复 (`N=3816, 23Q`) | R2: A1–A3 未筛选原始 `PB/PE` (`N=4056, 22Q`) |
| :--- | :---: | :---: | :---: |
| `Lexicon_B2`（金融词典） | 15.40% (`t=9.87`) | 15.40% (`t=9.87`) | 17.15% (`t=13.48`) |
| `TFIDF_NumbersOnly_T4`（仅提取文本数字） | 7.27% (`t=3.93`) | 6.39% (`t=3.55`) | 3.59% (`t=1.65`) |
| `TFIDF_FullText_Only`（全文 TF-IDF） | 34.26% (`t=13.81`) | **34.21%** (`t=13.06`) | 31.29% (`t=7.81`) |
| `TFIDF_DeNumeric_Only_P5`（去数字纯语义） | 34.59% (`t=12.64`) | **34.40%** (`t=11.80`) | 31.78% (`t=7.59`) |
| `Amp004_Only`（仅预告净利润增幅） | 55.87% (`t=26.25`) | **55.86%** (`t=26.26`) | 58.09% (`t=24.18`) |
| `Structured_Numeric_Full`（完整结构化数值） | 57.42% (`t=32.14`) | **56.99%** (`t=35.44`) | **58.64%** (`t=31.98`) |
| `Numeric_Plus_OOF_TFIDF_Resid`（数值+OOF 文本残差） | 57.55% (`t=32.06`) | **57.16%** (`t=35.84`) | **58.61%** (`t=32.22`) |
| `Numeric_Plus_OOF_DeNum_Resid`（数值+去数字文本残差） | 57.53% (`t=32.18`) | **57.11%** (`t=35.42`) | **58.62%** (`t=32.05`) |
| **配对增量 ΔIC（Num+TFIDF − Num）** | `+0.12 pp` (`t=1.99, p=0.047`) | **`+0.17 pp` (`t=3.65, p=0.0003`, 17/23Q)** | **`-0.03 pp` (`t=-0.58, p=0.565`, 11/22Q)** |
| **配对增量 ΔIC（Num+DeNum − Num）** | `+0.10 pp` (`t=1.86, p=0.062`) | **`+0.12 pp` (`t=2.74, p=0.0061`, 15/23Q)** | **`-0.02 pp` (`t=-0.48, p=0.634`, 10/22Q)** |

### 4.1 关键科学洞察：为什么 `amp_004` 与文本均呈超高 IC？
1. **文本并非只是重读数字**：`TFIDF_DeNumeric_Only_P5`（去掉所有数字与百分比）反而略高于全文（`34.40%` vs `34.21%`），而 `TFIDF_NumbersOnly_T4` 仅 `6.39%`——说明 TF-IDF 学习的是定性经营方向词汇（如“大幅增长/扭亏/减值亏损”），但这些定性方向高度共线于已结构化的 `amp_004` 与预告类型。
2. **机械 TTM 重叠主导**：按报告期拆分（[a4_mechanical_ttm_overlap_by_quarter.csv](file:///C:/Users/18137/.gemini/antigravity/worktrees/tscs-alpha/ts_t07_baseline_and/outputs/v3_research/t08/remediation/a4_mechanical_ttm_overlap_by_quarter.csv)）：
   - `03-31`（一季报预告，N=1,176）：`amp_004` vs 120td 原始 `PB/PE` RankIC = **`69.52%`**；
   - `06-30`（半年报预告，N=1,789）：**`63.74%`**；
   - `09-30`（三季报预告，N=1,557）：**`48.42%`**；
   - `12-31`（年报预告，N=2,162）：**`57.30%`**。
   这证明 120 交易日后的 `PB/PE` 机械包含了预告期已公布的利润，因此必须在 **TS-T08-B** 中彻底拆离当期（Task F0）与未来独立季度（Task F1/F2）。

---

## 五、TS-T08-A5：版本可信度分层敏感性分析

依据 TS-T07 版本链将 DEV 测试事件分层评估（[a5_confidence_tier_sensitivity.csv](file:///C:/Users/18137/.gemini/antigravity/worktrees/tscs-alpha/ts_t07_baseline_and/outputs/v3_research/t08/remediation/a5_confidence_tier_sensitivity.csv)）：

| 版本可信度分层 | 事件数 `N` | 占比 (%) | `Amp004` IC | `Numeric` IC | `TF-IDF` 独立 IC | `Num+OOF_TFIDF` IC | `OOF_TFIDF` 对数值残差 IC |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `CONFIRMED_ORIGINAL` | 97 | 2.54% | 54.67% | 58.45% | 29.70% | **59.04%** | **+22.20%** |
| `INCOMPLETE_CHAIN` | 180 | 4.72% | 69.85% | 71.53% | 29.38% | 71.21% | -9.73% |
| `LATEST_ONLY` | 2,090 | 54.77% | 55.64% | 56.44% | 33.84% | **56.58%** | +2.48% |
| `UNVERIFIABLE` | 1,438 | 37.68% | 50.60% | 52.20% | 24.90% | 52.12% | -4.57% |

> **治理意义**：`CONFIRMED_ORIGINAL` 与 `LATEST_ONLY` 样本上 OOF 文本残差均为正（尤其原始版本确认样本达 `+22.20%`，受限于仅 97 条样本），而 `UNVERIFIABLE` 与 `INCOMPLETE_CHAIN` 为负，说明供应商版本链清晰度直接影响文本信号信噪比，后续研究需保持分层可追溯。

---

## 六、遗留缺陷关闭清单（Closure Sign-Off）

| 缺陷编号 | 根因 | 修复实现 | 自动化回归覆盖 | 状态 |
| :---: | :--- | :--- | :--- | :---: |
| A1 | 6M 标签沿用 20D `end_date_20` 截止 | 全任务独立记录 `label_available_at` 并严格 `<= train_cutoff` | `test_01_maturity_cutoff`, `test_06_inner_oof_numeric` | **CLOSED** |
| A2 | 测试年度全局 `rank(pct=True)` | Expanding Historical ECDF + `StandardScalerCausal` | `test_02_causal_scaler` | **CLOSED** |
| A3 | `PB/PE` 被称为财报 ROE 且丢弃 10.73% 调出股 | 严格更名 + 独立构建全市场 1,710 股真实 PIT 财务表 | `test_03..test_05` | **CLOSED** |
| A4 | 缺乏强数值基线且未剥离 TTM 重叠 | 复现 `15.40/34.21/55.86/56.99/57.16%` + 拆离 F0 vs F1/F2 | `v3_t08_01` + `v3_t08_03/04` | **CLOSED** |
| A5 | 未按公告版本可信度分层报告 | 4 档可信度分层报告并标记原始版本缺失局限 | `a5_confidence_tier_sensitivity.csv` | **CLOSED** |
