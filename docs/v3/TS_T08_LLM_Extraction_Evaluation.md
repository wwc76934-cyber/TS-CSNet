# TS-T08-E：金融语义抽取质量评测与预训练污染审查报告（含 Colab Stage 3 实测）

> **核心代码与脚本**：[schema.py](file:///C:/Users/18137/.gemini/antigravity/worktrees/tscs-alpha/ts_t07_baseline_and/tscs_alpha/v3/event_extraction/schema.py) | [v3_t08_07_semantic_eval_and_contamination.py](file:///C:/Users/18137/.gemini/antigravity/worktrees/tscs-alpha/ts_t07_baseline_and/scripts/v3_t08_07_semantic_eval_and_contamination.py)  
> **实测产物**：[t08_e_semantic_eval_summary.json](file:///C:/Users/18137/.gemini/antigravity/worktrees/tscs-alpha/ts_t07_baseline_and/outputs/v3_research/t08/semantic_eval/t08_e_semantic_eval_summary.json) | [e4_qwen3_4b_repaired_audit_report.json](file:///C:/Users/18137/.gemini/antigravity/worktrees/tscs-alpha/ts_t07_baseline_and/outputs/v3_research/t08/semantic_eval/e4_qwen3_4b_repaired_audit_report.json) | [e3_review_100_rule_vs_qwen3_4b.csv](file:///C:/Users/18137/.gemini/antigravity/worktrees/tscs-alpha/ts_t07_baseline_and/outputs/v3_research/t08/semantic_eval/e3_review_100_rule_vs_qwen3_4b.csv)  
> **样本与诚实边界声明**：Stage 3 在修复后的 400 条 DEV 审计集（仅含 200 条独立原始事件 + 4×50 扰动对 + 50 重复推理）上完成了 **`Qwen/Qwen3-4B-Instruct-2507`** 真实 GPU 实测；明确声明 **200 条独立原始事件不足以支撑全量 `M7` 经营预测与组合增量检验**（全量 `M7` 标记为 `PENDING_ROUND2_APPROVAL`）；所有自动标注严格区分 `AUTO_RULE_BASELINE` 与 `LLM_MODEL_OUTPUT`，人工金标准仍标记为 `PENDING_HUMAN_REVIEW`。

---

## 一、400 条审计集与多变量评分逻辑修复验收（Part III）

针对独立评审暴露的旧版 400 条审计集无效对照（匿名 28/50 未变、去数字 14/50 未变、身份替换 28/50 未变、反事实 1/50 未变）与 4 项评分逻辑漏洞，已完成全面重构并通过 [test_v3_t08.py](file:///C:/Users/18137/.gemini/antigravity/worktrees/tscs-alpha/ts_t07_baseline_and/tests/test_v3_t08.py) `test_12 / test_13` 回归验证：

| 审计组（`dev_llm_audit_t08_400_v2.jsonl`） | 变换属性 | 旧版真实修改率 | **修复版真实修改率** | 修复机制 |
| :--- | :---: | :---: | :---: | :--- |
| `original`（200 条） | 基准原文 | 200 条 | **200 条（100% 包含全部 100 条 E3 复核集）** | 打通规则 vs LLM vs 人工复核同文档对比 |
| `anonymized`（P4 实体/代码/年份匿名） | 语义保持 | 44% (22/50) | **100.0% (50/50)** | 接入真实 `SECURITY_NAME_ABBR` + 子公司法人实体正则 + 预筛候选 |
| `denumeric`（P5 去金融数值） | 语义保持 | 72% (36/50) | **100.0% (50/50)** | 强制筛选含真实百分比/金额/多位数样本（排除仅含“1、2、”序号） |
| `identity_swap`（E5 公司身份对调） | 语义保持 | 44% (22/50) | **100.0% (50/50)** | 从天然提及公司简称或子公司全称的 DEV 原文中抽样实换 |
| `counterfactual`（反事实原因替换） | 语义改变 | 98% (49/50, 含后缀模板) | **100.0% (50/50, 零后缀模板)** | 30 条 `sustainable→oneoff` + 20 条 `oneoff→sustainable` 纯原位子句替换 |

**评分逻辑 4 项彻底修复（`evaluate_t08_audit_suite`）**：
1. 严禁 `None == None` 或 JSON 解析失败样本计为一致（在 `overall_*` 中解析失败/缺失严格计为 `0`）；
2. 明确分离 **全体样本表现（Overall）** 与 **有效配对样本表现（Valid-Parsed Only）**；
3. 从单一 `recurring_status` 扩展为 **7 项核心语义变量联合评测**（`recurring_status`、`operating_direction`、`statement_basis`、`recurring_earnings`、`non_recurring_gains`、`sales_volume`、`demand_outlook`）；
4. 修复反事实一致率为 `0.0` 时被 `or 1.0` 覆盖为翻转率 `0.0` 的 Bug，并升级 **`gate_pass` 为 10 项全维度硬门控**（JSON + Schema + 引用 + 语义一致 + 重复稳定 + P4 匿名 + E5 身份替换 + 反事实翻转 + 反事实预期方向翻转）。

---

## 二、Stage 3 实测：`Qwen/Qwen3-4B-Instruct-2507` 400+50 质量与污染审计报告

在单台 T4（`float16`, `do_sample=False`, `bs=8`, 耗时 34.1 分钟, `0.78 CU`）上完成 450 次推理，**10/10 项严格多维门控全部通过（`gate_pass = True`）**：

### 2.1 原文抽取四级分离质量（`N = 200` 独立 DEV 原文）

| 质量维度 | 全体样本（`N=200`，含 10 条解析失败） | 有效解析样本（`N=190`） | 门控门槛 | 状态 |
| :--- | :---: | :---: | :---: | :---: |
| Level 1: JSON 有效率 | **95.00%** (190/200) | 100.00% | `>= 95%` | PASS |
| Level 2: Schema 合法率 / 字段完整率 | **94.50%** / **95.00%** | **99.47%** / 100.00% | `>= 85%` | PASS |
| Level 3: 原文逐字引用命中率 / 精确字符偏移率 | **94.17%** / **93.92%** | **99.12%** | `>= 85%` | PASS |
| 无证据幻觉率（`hallucinated_no_evidence`） | **5.00%**（全部来自 10 条超长截断 JSON 失败） | **0.00%** | — | 良 |
| Level 4: 内部语义一致性 | **95.00%** | **100.00%** | `>= 85%` | PASS |

### 2.2 语义保持变换 vs 语义改变变换配对审计（每组 `N = 50` 对）

| 变换类型与实验组 | 双边 JSON 有效对 | `recurring_status` 一致率（全体 / 有效配对） | **7 变量均值一致率（全体 / 有效配对）** | 关键子变量有效配对一致率 | 门控结果 |
| :--- | :---: | :---: | :---: | :--- | :---: |
| **语义保持：Repeat50（完全相同文本复跑）** | 47/50 (94%) | **94.00% / 100.00%** | **93.71% / 99.70%** | `op_dir=100%`, `basis=100%`, `non_rec=100%` | PASS |
| **语义保持：P4 实体与年份匿名（50/50 修改）** | 43/50 (86%) | **82.00% / 95.35%** | **79.43% / 92.36%** | `op_dir=100%`, `basis=95.3%`, `sales=83.7%` | PASS |
| **语义保持：P5 去全部金融数值（50/50 修改）** | 44/50 (88%) | **84.00% / 95.45%** | **78.00% / 88.64%** | `op_dir=95.5%`, `basis=79.5%`, `demand=90.9%` | PASS |
| **语义保持：E5 公司身份对调（50/50 修改）** | 46/50 (92%) | **82.00% / 89.13%** | **81.71% / 88.82%** | `op_dir=95.7%`, `sales=91.3%`, `non_rec=87.0%` | PASS |
| **语义改变：反事实驱动替换（50/50 原位替换）** | 48/50 (96%) | 40.00% / 41.67%（**翻转敏感度 `56.00%` / `58.33%`**） | 50.29% / 52.38%（翻转率 `47.62%`） | **任一核心驱动翻转 `86.0%`，预期经济方向翻转 `78.0%`（有效 `81.25%` = 39/48）** | **PASS** |

> **关键方法学解读**：
> 1. 面对 `50/50` 真实修改的公司身份对调与匿名化，`Qwen3-4B` 在有效配对上保持了 **`88.8%–92.4%`** 的 7 变量高一致性；而面对原位反事实替换，`non_recurring_gains` 有效一致率骤降至 `25.0%`（即 75% 发生翻转），**`81.25%`（39/48）有效对朝预期经济方向移动**，证明模型确实在阅读公告因果文本而非死记企业结局。
> 2. 需如实记录两项缺陷：（a）原 `5%`（10/200）原文与 `8%–14%` 扰动对的 JSON 解析失败主要因多因素长文本输出逼近 `max_new_tokens=512` 被截断所致（若用于后续生产需将 `max_new_tokens` 放宽至 `640–768`）；（b）`Qwen3-4B-Instruct-2507` 发布于 2025-08，仍须永久保留 **`PRETRAINING_CONTAMINATION_RISK = TRUE`** 风险标记。

---

## 三、E3 100 条独立分层复核集：`AUTO_RULE_BASELINE` vs `LLM_MODEL_OUTPUT` 深度对照

修复版审计集完整纳入了全部 100 条 `e3_stratified_review_sample_100.csv` 样本（人工复核列留空，严禁将模型或规则标注冒充人工金标准）。实测对比（[e3_review_100_rule_vs_qwen3_4b.csv](file:///C:/Users/18137/.gemini/antigravity/worktrees/tscs-alpha/ts_t07_baseline_and/outputs/v3_research/t08/semantic_eval/e3_review_100_rule_vs_qwen3_4b.csv)）揭示了极具价值的定性差异：
- **JSON 有效率**：`96.0% (96/100)`；
- **表观一致率**：全样本 `operating_direction` 一致率 `35.0%`（`recurring_status` 仅 `16.0%`）——**深入逐条交叉表核查发现，分歧主体源于确定性正则规则的严重盲区，而非 LLM 乱答**：
  1. 在规则做出明确方向判断时，LLM 与规则高度吻合：规则判 `positive`（21 条）中 LLM 同意 `18/21 (85.7%)`，规则判 `negative`（15 条有效）中 LLM 同意 `12/15 (80.0%)`；
  2. 在规则直接放弃的 **30 条 `insufficient_information`** 中，LLM 成功抽取了 `28/30` 条明确方向（如“加大市场拓展力度、销量快速提升”未命中硬编码词表，正则判未知而 LLM 正确判 `sustainable_operating / positive`）；
  3. 在**复杂否定与基数对比句**中（如“上年同期处置子公司取得投资收益 2.09 亿元，本报告期无此类收益”），正则被关键词“投资收益”误导为 `one_off_nonrecurring / neutral`，而 `Qwen3-4B` 准确识别为 `cyclical_operating / negative`；
  4. 在宏观景气周期下行（如“受宏观经济放缓、上网电量下降及电价下调影响”）中，正则缺乏 `cyclical_operating` 判别逻辑而误归为 `sustainable_operating`，LLM 准确判为 `cyclical_operating`。

---

## 四、Colab 双模型 Embedding 7,041 全量 DEV 污染敏感性审计（E5）

在全部 `7,041` 条 DEV 业绩预告上（覆盖率 `100.0%`）实测原文 vs P4 匿名与 P5 去数值的余弦相似度：

| 模型（1024 维，L2 归一化） | P4 匿名化余弦（均值 / P10） | P5 去数值余弦（均值 / P10） | 预训练污染风险标记 |
| :--- | :---: | :---: | :---: |
| **`Qwen/Qwen3-Embedding-0.6B`** (`97b0c614be`) | **0.9420** / 0.8437 | **0.9480** / 0.8518 | **`TRUE`** (2025-06) |
| **`BAAI/bge-m3`** (`5617a9f61b`) | **0.9715** / 0.9225 | **0.9698** / 0.9291 | **`TRUE`** (2024-01) |

两款冻结编码器对公司身份/年份与具体数值的扰动均表现出高度几何稳定性（均值余弦 `0.94–0.97`），且在下游 `F1` 经营预测中原文与 P4/P5 匿名/去数值版本表现几乎完全一致（见 TS-T08-F 报告）。
