# TS-CSNet V3.0 — TS-T10 最终研究决策与 TS-T11 演进蓝图

**生成日期**：2026-12-27  
**研究分支**：`ts/v3-t10-forward-looking-text`  
**机器可读冻结决策**：[`outputs/v3_research/t10/final/t10_frozen_decisions_q1_q10.json`](../../outputs/v3_research/t10/final/t10_frozen_decisions_q1_q10.json)  
**15 维数据源评估矩阵**：[`outputs/v3_research/t10/final/t10_15dim_source_matrix.csv`](../../outputs/v3_research/t10/final/t10_15dim_source_matrix.csv)

> [!IMPORTANT]
> **资产与治理边界声明**：本阶段完整保护 V2.0 原始模型、TS-T07 冻结基线 `B0_Prime`、TS-T09 独立候选风控策略 `P2_Title_Rules_HardExcl`（经 Rem-2 20 种子匹配安慰剂全胜验证后继续原样保留、未再调参）、全部历史实验产物及模拟交易账本。**`2022–2025 TEXT_CONFIRM` 与 `2026` 数据 100% 严格封存，未在本阶段任何实验中被读取。**

---

## 一、TS-T10-G：六大候选文本源 15 维综合评估与路线分级

完整 15 维逐项打分表见 [`t10_15dim_source_matrix.csv`](../../outputs/v3_research/t10/final/t10_15dim_source_matrix.csv)，核心排序与路线结论如下：

| 排名与路线定级 | 数据源 | 15 维加权总分 (/100) | 覆盖率 / 沪深均衡 | 核心实证依据（TS-T10 Pilot） |
| :--- | :--- | :---: | :---: | :--- |
| **主线一 (`PRIMARY_ROUTE_1`)** | **S3/S3b 年报/半年报 MD&A 跨期增量 (*Directional Lazy Prices*)** | **90.7** | **99.5%–99.8%** (沪 48.6% / 深 51.4%) | **最大突破**：零退市偏差、100% 覆盖沪深中证 500；Pilot C 零样本方向信号 `B4a_LLM_DirLazy_Score` 对下一独立季扣非净利同比 RankIC = **`+24.15%` (`p=0.001`)**（控 B0 偏 IC **`+17.81%`, `p=0.034`**），显著碾压无向 *Lazy Prices*（`-1.83%`）、规则（`-2.12%`, 配对 `p=0.011`）、TF-IDF（`+14.26%`）与双 Embedding（`+7.82% / +2.44%`）；将下季基本面下行风险 AUC 从 B0 `0.7275` 提升至 **`0.7863`** |
| **主线二 (`PRIMARY_ROUTE_2`)** | **S1 巨潮投资者关系活动记录 + PIT 多期历史追踪 (Pilot B)** | **75.3** | 深市 **72%–93%** / 上交所 **0%** | **最高前瞻问答密度 + 历史连续率 96.4%**：Pilot B 引入 PIT 历史后在全部指标全面超越单篇静态阅读（下季营收 `+19.28%` 控 B0 偏 IC `+12.44% p=0.029`；未来第 2 季扣非净利 **`+15.93%` `p=0.010`** 控 B0 偏 IC `+13.24% p=0.027`；自主 `H-T10-N1` 探索性 20d 收益 `+14.68% p=0.016`、60d 控 A1 偏 IC **`+20.62% p=0.003`**）；需在 TS-T11 解决 `.DOC` 转换、企业简介模板剥离与深市偏置 |
| **备选一 (`BACKUP_ROUTE_1`)** | **S2 精准日常经营事件（合同/中标/投产/产销）** | **78.3** | 40.9% 年均 (深 53.6% / 沪 46.4%) | 6,799 条动态 CSI500 事件，99.1% PDF；34.4% 为无约束力框架协议，可作为 TS-T11 事件特征补充层 |
| **备选二 (`BACKUP_ROUTE_2`)** | **S5 开放发现 B5：股权激励计划草案绑定 KPI 门槛** | **74.9** | 13.2% 年均 (深 59.9% / 沪 40.1%) | 3,167 条记录、100% PDF，63.75% 可低成本规则提取多年业绩考核增速（中位 `+50%`），适合轻量事件叠加 |
| **前瞻补充 (`PROSPECTIVE_OOS_ONLY`)** | **S4 业绩说明会文字实录** | **70.8** | 2013–19 仅 15–31%，2021 骤升至 **95.8%** | 严重年代与幸存者偏差（调出股仅 39.9%），**严禁作为历史 DEV 主源**，保留为 2021+ 实盘上交所问答补充 |
| **搁置/否决 (`DEFERRED_OR_REJECTED`)** | **S6 东财调研 / S7 东财研报 / S8–S9 互动平台 / 年报供应链客户图谱** | **34.7** | 0% / 受阻 / 仅 19.0% 具名 | 东财调研历史截断为空、研报/互动平台网络受阻（严禁绕过）、332 份年报前五大客户具名率仅 18.98% |

---

## 二、核心研究问题 `Q1–Q10` 正式裁定（严格限定词表）

| 编号 | 核心研究问题 | 正式裁定 | 关键量化证据与限制边界 |
| :--- | :--- | :---: | :--- |
| **Q1** | A 股高价值前瞻性文本源 2013–2021 真实历史可得性与 PIT 质量 | **`VERIFIED`** | 1,193 只动态中证 500 股实网审计 + 1,184 份真实附件解析；发现并量化深沪不对称、2021 Word→PDF 格式断层、87.3% 调研披露滞后与 81% 客户匿名化 |
| **Q2** | 前瞻性文本是否包含超越结构化 PIT 财务（B0）的增量基本面信息 | **`SUPPORTED`** | Pilot C 零样本方向信号控 B0 下季扣非偏 IC `+17.81% (p=0.034)`、下行风险 AUC `0.7275 -> 0.7863`；Pilot B 控 B0 下季营收偏 IC `+12.44% (p=0.029)`、下 2 季扣非偏 IC `+13.24% (p=0.027)`；Pilot A 管理层回避度控 B0 偏 IC `-12.56% (p=0.012)` |
| **Q3** | 现代生成式 LLM 能否超越规则（B1）、TF-IDF（B2）与冻结 Embedding（B3） | **`SUPPORTED`** | Pilot C `B4a`（WF 子集 `+32.06%`）显著胜 B1 规则（`-2.12%`, 配对差 `+34.18% p=0.011`），下行风险 AUC `0.7848` 全面领先 B1/B2/B3a/B3b；Pilot B `B5a` 下 2 季扣非显著胜 B1（`+25.30% p=0.031`） |
| **Q4** | 真实 Colab T4 约束下开源 LLM 质量与性价比选型 | **`VERIFIED`** | **`Qwen/Qwen3-8B-AWQ`**（Schema 92.5–100%、引用 93.4–97.5%、零矛盾、重复性 100%、`1.84–2.98 CU/千篇`）确立为生产主力；`Qwen3-14B-AWQ`（100% Schema）为精标复核模型；`Qwen2.5-7B` 与 `DeepSeek-R1-Distill-7B` 均不达标 |
| **Q5** | 跨期 PIT 历史对比（Pilot B）是否优于单篇静态阅读（Pilot A） | **`SUPPORTED`** | 继 T09 风险公告之后，Pilot B 在共同 271–286 篇样本上对全部 4 项基本面指标与 20d/60d 收益一致正向提升（扣非 `+5.20% -> +15.25%`、下 2 季 `+2.47% -> +15.93%`）；因小样本单项配对 CI 尚宽，待 TS-T11 全量确证 |
| **Q6** | 历史 DEV 抽取是否通过反污染、反事实与原文溯源审计 | **`SUPPORTED`** *(人工金标：`PENDING_HUMAN_REVIEW`)* | 120 条零无操作审计：`Qwen3-8B-AWQ` 企业匿名 `r=1.000`、年份匿名 `r=0.866`、回避检出 `90.0%`、剥离历史诚实拒答 `100.0%`；50 篇盲评工作表已导出供人工复核 |
| **Q7** | 扣除提前定价与冻结 A1 得分后是否显现探索性收益预测潜力 | **`WEAK_EVIDENCE`** | Pilot B `H-T10-N1` 探索性 20d `+14.68% (p=0.016)`、60d 控 A1 偏 IC `+20.62% (p=0.003)`，但单篇 IR 与 Pilot C 收益尚不显著且 IR 存在 `+94.6 bps` 披露前抢跑；严格定位为探索性信号而非确认 Alpha |
| **Q8** | 是否已证实可在扣除成本后提升 `B0_Prime` 组合净超额 | **`PENDING_DATA`** | 本阶段为抽样 Pilot 可行性验证，尚未开展全量 DEV 语义生产与全周期双周组合回测，确认期保持 100% 封存 |
| **Q9** | TS-T09 六项遗留问题是否完全修复及 `P2` 策略去留 | **`VERIFIED`** | 六项遗留全部闭环；`P2`（6.138%, IR 1.3306）在 20 种子匹配随机安慰剂中 **20/20 全胜**（`p_emp=0.0476`）且击败三大结构化安慰剂，继续原样冻结保留 |
| **Q10** | 是否进入 TS-T11 全量 DEV 双主线生产与组合融合验证 | **`SUPPORTED`** | 基本面增量、反污染通过、算力充分（余 `46.98 CU` 足以覆盖全量 DEV 双主线 ~31 CU），强烈建议批准立项 TS-T11 |

---

## 三、TS-T11 下一阶段可执行研究蓝图

在用户审阅批准进入 TS-T11（建议分支 `ts/v3-t11-full-dev-forward-alpha`）后，按以下四步推进，**在独立评审通过前继续严格封存 `2022–2025 TEXT_CONFIRM`**：

1. **主线一全量生产（P0，约 16 CU）**：采集并解析 2013–2021 动态中证 500 全部年报 MD&A 跨期对（约 6,000 组，沪深 100% 均衡），用 `Qwen/Qwen3-8B-AWQ` 生产全量 *Directional Lazy Prices* 语义因子，检验其在全周期（2016–2021 WF）基本面预测与低频（年度/半年度换仓，近零额外换手！）融合 `B0_Prime` 组合的净超额与下行风险控制价值。
2. **主线二全量生产与工程修复（P0，约 14.5 CU）**：补齐 `.DOC` 无头离线转换、落地 Case 4 暴露的“企业简介模板剥离器”与“双周调仓期去重聚合器”，将 2014–2021 深交所多期 IR 链压缩为 ~4,200 份高信噪比 PIT 历史节点，检验 `H-T10-N1`（非回避具体性）与 `B5a` 在深市成分股上的低自由度正交残差 Alpha 及与 `B0_Prime` + `P2` 的正交叠加效果。
3. **融合建模铁律**：根据 TS-T10 负面教训，**严禁对 15+ 原始枚举列做高自由度堆叠**；统一采用零样本理论因子（`DirLazy_Score`、`H-T10-N1`、`NegEvasiveness`、`Downside_Headwind`）与低自由度正交化打分融合，严格执行双周调仓成本、行业与 Beta 约束以及 20 种子匹配安慰剂检验。
4. **确认期启封前置门槛**：仅当 TS-T11 在全量 DEV（2016–2021）完成预注册融合、通过独立评审并冻结唯一候选配置（以及可选完成 `t10_blind_human_review_50.csv` 人工抽检）后，再经用户明确授权，启动唯一一次 `2022–2025 TEXT_CONFIRM` 正式验证。

---

## 四、本阶段交付产物索引

- **研究报告（10 篇，全仓库相对链接）**：
  - [`TS_T10_T09_Remediation.md`](TS_T10_T09_Remediation.md)
  - [`TS_T10_Research_Retrospective.md`](TS_T10_Research_Retrospective.md)
  - [`TS_T10_Frontier_Literature_Review.md`](TS_T10_Frontier_Literature_Review.md)
  - [`TS_T10_Financial_Text_Source_Audit.md`](TS_T10_Financial_Text_Source_Audit.md)
  - [`TS_T10_Investor_Relations_Feasibility.md`](TS_T10_Investor_Relations_Feasibility.md)
  - [`TS_T10_Semantic_Value_Case_Studies.md`](TS_T10_Semantic_Value_Case_Studies.md)
  - [`TS_T10_Forward_Looking_Factor_Design.md`](TS_T10_Forward_Looking_Factor_Design.md)
  - [`TS_T10_LLM_Pilot_Experiments.md`](TS_T10_LLM_Pilot_Experiments.md)
  - [`TS_T10_PIT_and_Bias_Audit.md`](TS_T10_PIT_and_Bias_Audit.md)
  - [`TS_T10_Compute_and_Data_Budget.md`](TS_T10_Compute_and_Data_Budget.md)
  - [`TS_T10_Final_Decision.md`](TS_T10_Final_Decision.md)
- **可视化图表（4 张实证图）**：[`fig1_t09_remediation_p2_placebos.png`](../../outputs/v3_research/t10/figures/fig1_t09_remediation_p2_placebos.png)、[`fig2_source_coverage_exchange_asymmetry.png`](../../outputs/v3_research/t10/figures/fig2_source_coverage_exchange_asymmetry.png)、[`fig3_pilot_b0_b6_fundamental_ic.png`](../../outputs/v3_research/t10/figures/fig3_pilot_b0_b6_fundamental_ic.png)、[`fig4_contamination_counterfactual_audit.png`](../../outputs/v3_research/t10/figures/fig4_contamination_counterfactual_audit.png)
- **可复用跨项目代码**：[`tscs_alpha/v3/text_sources/__init__.py`](../../tscs_alpha/v3/text_sources/__init__.py)、[`pilot_schemas.py`](../../tscs_alpha/v3/text_sources/pilot_schemas.py)、[`colab/t10_gpu_runners/`](../../colab/t10_gpu_runners/)、[`tests/test_v3_t10.py`](../../tests/test_v3_t10.py)
