# TS-CSNet V3.0 — TS-T09-E：金融风险 20 维 LLM 结构化理解与确定性财务算子

> **核心目标**：系统修复 TS-T08 Round-1 暴露的全部 LLM 语义缺陷（`120/120 first_disclosure` 状态坍缩、换行导致精确偏移率跌至 `19.28%`、512 Token 截断、长正文盲截及金额口径混淆），构建“LLM 客观事实抽取 + 确定性 PIT 财务算子 + 规则与模型混合校核”的分层架构。  
> **核心代码**：[tscs_alpha/v3/risk_extraction/\_\_init\_\_.py](../../tscs_alpha/v3/risk_extraction/__init__.py)  
> **GPU 推理器**：[colab/t09_gpu_runners/run_llm_multi_job.py](../../colab/t09_gpu_runners/run_llm_multi_job.py)、[colab/t09_gpu_runners/run_round_c_chunk.py](../../colab/t09_gpu_runners/run_round_c_chunk.py)  
> **评测结果**：[outputs/v3_research/t09/semantic_eval/f2_model_and_retrieval_comparison.csv](../../outputs/v3_research/t09/semantic_eval/f2_model_and_retrieval_comparison.csv)

---

## 一、E1：20 维条件化金融风险 Schema 设计

严禁要求大语言模型猜测未来股价、未来收益或交易买卖建议；LLM 仅被允许从当前公告与严格 PIT 历史上下文中抽取 20 项客观、可核验的风险事实变量：

1. **事件与主体**：`event_type`（12 类枚举）、`risk_subject`（自由文本，明确原告/被告角色）、`subject_relationship`（区分 `listed_company`、`subsidiary`、`controlling_shareholder`、`actual_controller`、`director_officer`、`guarantor_counterparty`、`multiple`、`UNKNOWN`）。
2. **确定性与严重度**：`event_certainty`、`severity_level`（`critical`/`high`/`medium`/`low`/`routine_boilerplate`/`UNKNOWN`）、`is_boilerplate`（布尔）。
3. **动态生命周期（分离阶段与变化方向）**：`disclosure_stage`（8 状态枚举：`FIRST_DISCLOSURE` / `FOLLOW_UP` / `ESCALATION` / `MITIGATION` / `RESOLUTION` / `ROUTINE_NOTICE` / `CORRECTION` / `UNKNOWN`）、`escalation_or_mitigation`（8 方向枚举，显式区分 `resolution_adverse` 与 `resolution_favorable`）、`incremental_information`（4 档增量信息）。
4. **量化金额与法律性质**：`involved_amount`（结构化对象 `{stated, value_num, unit, bound_type, raw_text}`）、`currency`（`CNY`/`USD`/`HKD`/`EUR`/`OTHER`/`NOT_APPLICABLE`/`UNKNOWN`）、`amount_type`（区分 `litigation_claim`、`confirmed_loss_or_penalty`、`debt_default_overdue`、`frozen_assets_or_account`、`guarantee_exposure`、`impairment_provision`、`pledged_shares_value`）。
5. **经营/财务冲击与证据**：`potential_financial_loss`、`operating_impact`、`liquidity_impact`、`going_concern_risk`、`legal_or_regulatory_status`、`reversibility`、`uncertainty`、`evidence_quotes`（1–3 句逐字原文证据）。

---

## 二、E2：确定性金融财务算子（严格分离语言理解与算术比例）

为避免 LLM 算术幻觉及将“诉讼涉案金额”误当“已确认财务损失”，所有货币换算与财务实质性比例均交由 [compute_deterministic_materiality_ratios](../../tscs_alpha/v3/risk_extraction/__init__.py) 在本地确定性计算：
- **单位与多币种折算**：统一将 `yuan`/`wan_yuan`/`yi_yuan` 与 `CNY`/`USD`(6.80)/`HKD`(0.87)/`EUR`(7.60) 折算为人民币元，并显式标记 `is_non_cny` 与 `amount_unit_valid`（在 160 篇评测集上 `Qwen3-8B` 金额检测 F1 达 **`0.7887`**、单位合法率 **`96.92%`**）。
- **角色与风险性质经济权重**：
  - 上市公司仅作为**原告/申请人**追索货款的诉讼请求：`role_weight = 0.25`（信用回收风险而非直接负债）；
  - **控股股东/实控人/董监高**质押或冻结：`role_weight = 0.35`（治理与控制权间接风险）；
  - 上市公司作为**被告**的一般未决诉讼请求：`role_weight = 0.50`（或有风险，非已确认损失）；
  - 银行账户/核心资产冻结或担保代偿：`role_weight = 0.75`；
  - 生效处罚、大额减值计提、明确债务逾期违约：`role_weight = 1.00`。
- **严格 PIT 资产负债表缩放**：所有分母（流通市值 `float_mv_rmb`、归母净资产 `pit_parent_equity`、TTM 归母净利润 `pit_ttm_parent_np`、总资产 `pit_total_assets`）均严格对齐 `first_available_date <= pub_date` 的 PIT 财报记录（[tests/test_v3_t09.py](../../tests/test_v3_t09.py) `test_06_07` 全覆盖验证）。

---

## 三、E3：全面修复 TS-T08 Round-1 LLM 错误及检索消融对照

### 3.1 长文本防盲截策略
针对 `1,494` 篇 DEV 风险 PDF 中 `8.57%`（`128` 篇）超过 2,048 Token 的长公告，[build_risk_llm_excerpt](../../tscs_alpha/v3/risk_extraction/__init__.py) 严格保留首尾 2 段并按风险/金额/财务影响关键词密度精选核心段落，同时记录 `coverage_mode`（`full_body` vs `salient_paragraph_selection`）与精确 `char_coverage_ratio`，绝不将截断正文冒充全文分析。

### 3.2 `R0` vs `R1` vs `R5` vs `Rule+LLM Hybrid` 消融对照（160 篇分层评测集）

| 模型与上下文模式 | JSON 合法率 | Schema 合法率 | 精确原文偏移率 | 归一化证据匹配 | 活跃阶段类别数 | 最大阶段占比 | 内部矛盾率 | 阶段 Macro-F1 (Silver) | Hybrid 阶段 F1 (Silver) | 升级召回率 (Silver) | 例行误报率 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| *T08 旧基线 (`Qwen3-4B`, 单篇)* | *~97%* | *~85%* | *19.28%* | *~95%* | ***1 (坍缩)*** | ***100.0%*** | *—* | *~0.08* | *—* | *0.0%* | *—* |
| `Qwen3-4B fp16` + `R0_NONE` | 96.88% | 86.25% | 78.40% | 88.10% | 5 | 62.58% | 12.50% | 0.1895 | 0.2114 | 0.0% | 0.00% |
| `Qwen3-4B fp16` + `R1_STATS` | 95.63% | 80.63% | 75.52% | 86.77% | 6 | 60.78% | 10.62% | 0.2110 | **0.2832** | 15.0% | 0.00% |
| `Qwen3-4B fp16` + `R5_HYBRID` | 96.88% | 83.13% | 80.10% | 88.13% | **7** | 55.48% | **7.50%** | 0.2242 | 0.2690 | 10.0% | 0.00% |
| `Qwen2.5-7B nf4` + `R0_NONE` | 97.50% | 87.50% | 68.85% | 75.10% | 5 | 57.05% | 25.62% | 0.1784 | 0.2589 | 32.5% | 4.17% |
| `Qwen2.5-7B nf4` + `R5_HYBRID` | 98.12% | 85.00% | 67.60% | 76.56% | 5 | 61.78% | 23.13% | 0.2000 | 0.2373 | 25.0% | 8.33% |
| **`Qwen3-8B nf4` + `R5_HYBRID`** | **97.50%** | **93.75%** | **85.83%** | **90.42%** | 4 | **45.51%** | **8.13%** | **0.2518** | 0.2651 | **40.0%** | 8.33% |

### 3.3 核心修复结论与剩余错误分析
1. **彻底根治状态坍缩**：在 `Qwen3-4B` 上，引入 PIT 历史背景使活跃阶段数从 T08 的 1 类增至 **7 类**，`FIRST_DISCLOSURE` 过度预测从 `21` 篇降至 `10` 篇，`FOLLOW_UP` 从 `15` 篇增至 `32` 篇，内部矛盾率从 `12.50%` 降至 **`7.50%`**；在 `Qwen3-8B` 上最大阶段占比进一步降至 **`45.51%`**，升级召回率跃升至 **`40.0%`**。
2. **彻底修复证据换行断行问题**：基于 `clean_text` 抽取并通过 `clean_to_raw` 可逆偏移映射回原始 PDF，精确字符偏移率从 T08 的 **`19.28%`** 跃升至 **`80.10%`（4B）** 与 **`85.83%`（8B）**（归一化匹配率 `90.42%`）。
3. **Rule + LLM Hybrid 价值**：确定性历史硬规则（同案/既往同类存在时禁止输出 `FIRST_DISCLOSURE`）可将 `R1`/`R5` 的阶段 Macro-F1 再提升 **+1.3 至 +7.2 个百分点**。
4. **诚实记录剩余局限**：即使 `Qwen3-8B`，在 `disclosure_stage` 中仍倾向将升级类进展标为 `FOLLOW_UP` 而把升级信息写入 `escalation_or_mitigation` 字段；因此在下游 `M8` 建模中同时纳入两字段及 Hybrid 阶段编码至关重要。
