# TS-T08-E：金融语义抽取质量评测与预训练污染审查报告

> **核心代码与脚本**：[schema.py](file:///C:/Users/18137/.gemini/antigravity/worktrees/tscs-alpha/ts_t07_baseline_and/tscs_alpha/v3/event_extraction/schema.py) | [v3_t08_07_semantic_eval_and_contamination.py](file:///C:/Users/18137/.gemini/antigravity/worktrees/tscs-alpha/ts_t07_baseline_and/scripts/v3_t08_07_semantic_eval_and_contamination.py)  
> **审计产物**：[t08_e_semantic_eval_summary.json](file:///C:/Users/18137/.gemini/antigravity/worktrees/tscs-alpha/ts_t07_baseline_and/outputs/v3_research/t08/semantic_eval/t08_e_semantic_eval_summary.json) | [e3_stratified_review_sample_100.csv](file:///C:/Users/18137/.gemini/antigravity/worktrees/tscs-alpha/ts_t07_baseline_and/outputs/v3_research/t08/semantic_eval/e3_stratified_review_sample_100.csv) | [e4_rule_baseline_4level_validation_400.csv](file:///C:/Users/18137/.gemini/antigravity/worktrees/tscs-alpha/ts_t07_baseline_and/outputs/v3_research/t08/semantic_eval/e4_rule_baseline_4level_validation_400.csv)  
> **诚实边界声明**：所有自动规则标注均显式标记为 `AUTO_RULE_BASELINE`，**绝不伪装为人工金标准**；Colab `Qwen3-4B-Instruct-2507` 生成式抽取待用户端执行回传（当前状态 `PENDING_USER_COLAB_EXECUTION`），已内置一键导入后的全自动 4 级评测衔接；本地 `BAAI/bge-small-zh-v1.5`（2023-09-12 发布）显式保留 **`PRETRAINING_CONTAMINATION_RISK = TRUE`** 标记。

---

## 一、15 变量金融语义本体与 5 档证据约束体系（TS-T08-E1 & E2）

为彻底避免将复杂业绩披露强行压扁为单一情绪打分，在 [schema.py](file:///C:/Users/18137/.gemini/antigravity/worktrees/tscs-alpha/ts_t07_baseline_and/tscs_alpha/v3/event_extraction/schema.py) 升级构建了 `SCHEMA_VERSION = "v3_t08_event_extraction_v2"` 金融语义本体：

1. **15 项多标签金融语义变量（`SEMANTIC_ONTOLOGY_E1`）**：
   - **经营需求与量价**：`demand_outlook`（需求展望）、`sales_volume`（产品销量）、`pricing_power`（定价能力）、`order_growth`（订单变化）；
   - **产能成本与盈利能力**：`margin_pressure`（毛利率压力）、`capacity_utilization`（产能利用率）、`cost_pressure`（成本压力）、`business_expansion`（业务扩张）；
   - **盈利持续性与一次性项**：`recurring_earnings`（可持续主营 / 周期 / 一次性驱动 / 混合）、`non_recurring_gains`（政府补助、资产处置、投资收益及大额减值）；
   - **风险与披露特征**：`cashflow_risk`（现金流风险）、`credit_risk`（客户信用与坏账风险）、`earnings_uncertainty`（盈利不确定性）、`management_confidence`（管理层信心）、`disclosure_specificity`（量化具体程度）。
2. **5 档证据依据（`statement_basis`）与字符偏移定位**：
   - 严格区分 `FACT`（原文事实陈述）、`MANAGEMENT_CLAIM`（管理层归因或展望）、`INFERENCE`（基于多线索的谨慎推断）、`UNKNOWN`（信息不足拒答）、`CONFLICT`（原文矛盾）。
   - `locate_evidence_offsets()` 为每条引用的 `evidence_spans` 精确计算 `evidence_start`、`evidence_end` 与 `exact_match / compact_match`。
3. **严格隔离设计**：抽取提示词与验证器均严禁接触任何未来股价、未来财报或策略回测结果。

---

## 二、10 层分层复核评测集（TS-T08-E3）

基于 DEV（2013–2021）`7,041` 条业绩预告文本，构建了 100 条可直接人工快速复核的分层抽样工作表 [e3_stratified_review_sample_100.csv](file:///C:/Users/18137/.gemini/antigravity/worktrees/tscs-alpha/ts_t07_baseline_and/outputs/v3_research/t08/semantic_eval/e3_stratified_review_sample_100.csv)（每层 10 条，含 `human_review_recurring_status` 与 `human_review_notes` 留空复核列，并将规则初标显式标注为 `AUTO_RULE_BASELINE`）：

| 分层编号与名称 | 抽样条数 | 典型考察难点 |
| :--- | :---: | :--- |
| `01_main_business_growth` | 10 | 纯主营销量/订单/产能驱动的持续增长 |
| `02_profit_decline` | 10 | 非亏损状态下盈利下滑的经营原因识别 |
| `03_one_off_gains` | 10 | 政府补助/投资收益/股权出售等一次性增利 |
| `04_multi_driver_mixed` | 10 | 主营增长与非经常损益/减值并存的多标签场景 |
| `05_turnaround_to_profit` | 10 | 扭亏为盈是否具备主营可持续性 |
| `06_loss_expansion_or_first_loss` | 10 | 首亏/增亏/续亏中的减值与需求恶化区分 |
| `07_forecast_revision` | 10 | 业绩预告修正文本中的方向逆转 |
| `08_negation_expressions` | 10 | 含“不再/并非/未能/剔除/扣除”等复杂否定句 |
| `09_operating_risk_impairment` | 10 | 商誉减值/坏账/诉讼/停产等经营风险 |
| `10_insufficient_or_short` | 10 | 极短文本或“详见公告”型信息不足正确拒答 |

---

## 三、4 级分离质量验证协议实测（TS-T08-E4）

`validate_t08_extraction_output()` 强制将结构化抽取质量拆分为互不混淆的四个独立层级：
1. **Level 1 (`json_valid`)**：输出可解析为合法 JSON 对象；
2. **Level 2 (`schema_valid` & `required_field_completeness`)**：全部顶层必填字段与 15 项语义枚举严格合法；
3. **Level 3 (`citation_exists_rate` & `exact_offset_rate`)**：引用片段为原文逐字连续子串且精确命中字符偏移（避免编造证据）；
4. **Level 4 (`semantic_consistency_ok` & 经济正确性)**：内部逻辑一致（如 `recurring_status="sustainable_operating"` 与 `recurring_earnings="one_off_driven"` 冲突即判否），以及面向真实未来经营指标的经济有效性与反事实敏感性。

在 400 条 TS-T08 审计语料（`corpus_llm_audit_t08_400.jsonl`：200 原文 + 50 匿名 + 50 去数值 + 50 反事实替换 + 50 身份对调）上，确定性规则抽取基线与单元测试（[test_v3_t08.py](file:///C:/Users/18137/.gemini/antigravity/worktrees/tscs-alpha/ts_t07_baseline_and/tests/test_v3_t08.py) `test_08`）实测结果如下：

| 评测指标 | 规则基线实测（`N=400`） | Colab `Qwen3-4B-Instruct-2507` |
| :--- | :---: | :---: |
| Level 1: JSON 有效率 | 100.0% | `PENDING_USER_COLAB_EXECUTION` |
| Level 2: Schema 与字段完整率 | 100.0% / 100.0% | `PENDING_USER_COLAB_EXECUTION` |
| Level 3: 原文逐字引用命中率 / 精确偏移率 | 100.0% / 100.0% | `PENDING_USER_COLAB_EXECUTION` |
| Level 4: 内部语义一致性通过率 | 100.0% | `PENDING_USER_COLAB_EXECUTION` |
| E5 身份对调完全不变率（50 对） | **100.0%** | 待回传核验 |
| 反事实驱动替换质量分漂移（50 对） | **-0.0373**（方向正确下降） | 待回传核验 |

> **方法论警示**：规则基线在 L1–L3 达到 100% 仅证明确定性管线与验证器严格无漏洞，绝不代表其语义理解深度优于 LLM；对复杂否定句、长句隐含因果及跨句冲突的真实判别力，需在 Colab `Qwen3-4B` 回传 400 条结果后与人工复核抽样对照评估。

---

## 四、未来信息污染与语义敏感性专项实测（TS-T08-E5）

参考 Glasserman & Lin (2023) 对大语言模型金融回测中前视偏差与记忆污染的审计框架，我们对本地冻结编码模型 **`BAAI/bge-small-zh-v1.5`**（2023-09-12 发布，训练期覆盖 2013–2021 DEV，故标记 **`PRETRAINING_CONTAMINATION_RISK = TRUE`**）在 4 组严格配对的 50 对审计样本（共 200 对扰动）上构造了**无监督语义质量轴**（由“主营业务销量与毛利率改善”原型向量减去“出售子公司一次性投资收益与政府补助”原型向量单位化定义，**全程零使用任何盈利或收益标签**），实测结果如下：

| 扰动实验组（每组 `N = 50` 对） | 原文与扰动余弦相似度（均值 / P10） | 原文质量轴均值 | 扰动后质量轴均值 | 质量轴位移 `Δ` | 质量轴秩相关 `ρ` | 扰动后质量分下降比例 | 审计解读 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| **P4 实体与年份匿名化**（遮蔽公司名、代码、年份） | **0.9879** / 0.9613 | +0.0921 | +0.0877 | -0.0044 | **0.9934** | 38.0% | 匿名化信息损失极低，向量表征几乎不依赖公司身份或年份记忆 |
| **E5 公司身份对调**（替换为无关虚构企业） | **0.9879** / 0.9613 | +0.0921 | +0.0877 | -0.0044 | **0.9934** | 38.0% | 对企业身份高度不变，未表现出依赖特定知名公司名称的异常跳变 |
| **P5 去数值纯语义**（剥离全部数字、百分比、金额） | **0.9688** / 0.9198 | +0.0921 | +0.0844 | -0.0077 | **0.9761** | 56.0% | 即使移除全部数字，仍保留 97%+ 的语义几何结构 |
| **反事实原因替换**（保持数字不变，主营增长替换为一次性损益） | **0.9341** / 0.8703 | +0.0921 | **+0.0393** | **-0.0527 (-57.2%)** | **0.5698** | **78.0%** | 面对实质原因反事实替换，质量轴大幅下挫 57%，78% 样本正确转向低持续性 |

### 4.1 预训练污染诚实声明
- 尽管 P4 匿名化与 E5 身份对调实测显示 `bge-small-zh-v1.5` 的向量几何对企业名称与年份高度不敏感（`ρ = 0.9934`），且在反事实原因替换下表现出强烈的真实语义响应（质量轴下降 `57.2%`），**但我们绝不因此宣称“已完全消除预训练污染”**。
- 现代预训练语言模型仍可能通过行业宏观措辞（如“2020 疫情”“新能源补贴退坡”“光伏硅料涨价”）间接识别历史宏观体制；因此，本阶段所有基于 2023–2025 年发布模型的历史 DEV 结果均保留 **`PRETRAINING_CONTAMINATION_RISK = TRUE`** 风险标识，并最终需通过冻结后新增前瞻样本（Prospective OOS）实现无污染终验。
