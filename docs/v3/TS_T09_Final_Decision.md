# TS-CSNet V3.0 — TS-T09 综合研究评估、Q1–Q10 正式裁决与下一阶段规划报告

**项目分支**：`ts/v3-t09-risk-intelligence`（基于 TS-T08 Round-1 提交 `8953e17ec0e455885d9ceff6b42736cd9044cb7d`）  
**研究治理状态**：`V2.0` 与 `B0_Prime` 严格冻结；`2022–2025 TEXT_CONFIRM` **继续严格封存**；`2026` 零接触；实盘/模拟账本零修改  
**机器可读冻结裁决**：[`t09_frozen_decisions_q1_q10.json`](../../outputs/v3_research/t09/final/t09_frozen_decisions_q1_q10.json)  
**Colab 算力对账**：起始 `78.35 CU` → 最终 **`52.72 CU`**（总实耗 **`25.63 CU <= 35.00 CU` 自主上限**，`Active assignments: 0`）

---

## 一、核心执行摘要

TS-T09 以最高量化研究标准，针对重大风险公告长文本理解、严格 PIT 历史事件检索、现代多模型大模型（`Qwen3-4B / Qwen2.5-7B / Qwen3-8B`）结构化风控抽取、双模型滑窗 Embedding（`Qwen3-Embedding-0.6B / BAAI/bge-m3`）以及冻结中证 500 指数增强基线 `B0_Prime` 上的真实组合风控落地，完成了全部 10 项工作流（`T09-A` 至 `T09-J`）。

本阶段交付了**两项高度扎实的正向突破**与**三项同样高价值的严格负面结论**：

1. **正向突破一（真实组合经济价值）**：修复了 TS-T08 `G5` 的后投影权重恢复漏洞后，最简洁、零 GPU 成本的确定性实质风险标题硬剔除规则 **`P2_Title_Rules_HardExcl`** 在冻结 `B0_Prime`（WF `2016–2021`）上将年化净超额从 `5.477%`（`IR 1.1806`）提升至 **`6.138%`（`+66.1 bps/yr`、`IR = 1.3306`、`+0.1500`、`NW t = 3.308, p = 0.0009`）**，在 5/6 个年份跑赢，通过全部 **11 项安慰剂测试**与 **30bp 极端成本压力测试**，且 62% 收益直接源自真实规避风险股暴跌（`+39.40 bps/yr`），几乎零 Beta 与风格偏移；叠加日频突发风险即刻退出覆盖层后（探索性诊断 `DIAG_P2_Daily_pro_rata_held`）进一步达到 **`6.293%`（`IR 1.3590`, `p = 0.0003`）**。
2. **正向突破二（PIT 历史检索对 8B LLM 的严格显著赋能）**：在严格解决 T08 `first_disclosure` 类别坍缩（恢复至 4–7 类、精确引用偏移升至 `81.3%–85.8%`）后，在完全相同模型（`Qwen/Qwen3-8B-AWQ`）与全量 `N = 880` WF 样本上，注入严格 PIT 历史事件上下文（`R5_HYBRID` vs `R0_NONE`）将可规避 20 日尾部重挫 ROC-AUC 从 `0.5552` 显著提升至 **`0.6114`（`+5.62 pp`，`Firm p = 0.002`，Holm-Bonferroni 校正 `p = 0.032`，6/6 年份全胜）**，Top-15% 预警样本可规避损失由 `-3.073%` 翻倍加深至 **`-6.164%`**（原始 20 日损失达全表最深的 **`-8.864%`**），且显著优于同检索下的 `Qwen3-4B`（`0.5469`, `+6.45 pp`）。
3. **严格负面结论一（正文相对标题增量证伪）**：扩样至 1,494 篇解析正文（`N = 880`, 398 家公司）后，T08 小样本 282 篇中观测到的“正文显著优于标题”假象彻底消失（TF-IDF `-0.08 pp`, `BGE-M3 +0.84 pp, p=0.608`, `Qwen3-Emb -5.47 pp, p=0.008`）。
4. **严格负面结论二（预测层未能超越强结构化 `M0`）**：20 维 PIT 量价与基本面风险因子 `M0_Structured_Logit` 以 `ROC-AUC = 0.6895 / PR-AUC = 0.3363` 稳居第一，所有纯文本模型及内折堆叠融合（`M9` `0.6455–0.6696`）均未超越 `M0` 的整体 20 日 AUC（尽管损失拆解证实 `M0` 主捕暴涨后回调而 `M8` 主捕低涨幅基本面黑天鹅）。
5. **严格负面结论三（组合层 LLM / Embedding / M9 全面落后于简单实质风险规则 `P2`）**：无论在全事件池主阶梯（`P5–P8` 落后 `P2` `-39.5` 至 `-61.5 bps/yr`）还是在严格限定于实质风险内部的材质门控诊断（落后 `P2` `-41.7` 至 `-57.7 bps/yr, p <= 0.0046`），复杂概率风控模型均未能超越 `P2`。其根本经济学原因在于：**500 只宽基增强组合单股可替代性极强（误剔机会成本接近零），而复杂模型漏报放行实质风险股的非对称尾部跌停代价极高**。

---

## 二、Q1–Q10 正式研究裁决总表

严格使用预注册裁决枚举 `{SUPPORTED, WEAK_EVIDENCE, INCONCLUSIVE, REJECTED, PENDING_DATA, PENDING_HUMAN_REVIEW}`：

| 编号 | 核心研究问题 | 正式裁决 | 关键实证依据与精确指标 |
|---|---|---|---|
| **Q1** | 重大风险公告 PDF 正文相对标题是否提供稳定、可复现的尾部风险预测增量？ | **`REJECTED`** | 扩样至 `N = 880`（398 公司）后：TF-IDF `-0.08 pp (p=0.996)`，`BGE-M3` `+0.84 pp (p=0.608)`，`Qwen3-Emb-0.6B` `-5.47 pp (p=0.008)`；原 T08 `+10.1 pp` 为小样本与 2018 集中偏差。 |
| **Q2** | 严格 PIT 历史事件检索与动态生命周期推理能否显著改善风险理解与风险预测？ | **`SUPPORTED`** | 160 篇语义评测中同模型 `8B-AWQ R5 vs R0` 升级召回由 `0.0% → 22.5%`、Hybrid Stage F1 由 `0.2494 → 0.3030`；全量 `N=880` WF 中 `M8 (8B R5)` 相对 `M7 (8B R0)` AUC **`+5.62 pp`**（`Firm p=0.002`, **`Holm p=0.032`**, `Block p=0.000`, `6/6` 年全胜），Top-15% 可规避损失翻倍（`-3.073% → -6.164%`）。 |
| **Q3** | 现代 LLM（含更强开源 8B 模型）能否在语义抽取与风险预测上全面超越规则、TF-IDF 与冻结 Embedding？ | **`WEAK_EVIDENCE`** | 语义抽取与极端尾部聚焦表现突出（`Qwen3-8B` 显著胜出 `4B` 与 `2.5-7B`，`8B R5` 较 `4B R5` 下游 AUC `+6.45 pp`, `p=0.076`，并捕捉到全表最深 `-8.864%` 原始暴跌）；但整体 ROC-AUC（`0.6114`）未能超越 `BGE-M3`（`0.6461`）、`TF-IDF`（`0.6195`）与 `M1`（`0.6265`），且独立人工金标准尚未完成。 |
| **Q4** | 在控制强结构化量价与基本面风险因子 `M0` 后，文本风险变量是否仍具备统计显著的增量预测力？ | **`REJECTED`** | `M0_Structured_Logit`（`ROC-AUC = 0.6895`, `PR-AUC = 0.3363`, `BSS = +0.0531`）领跑全部 23 个模型；所有严格内折因果堆叠 `M9a/b/c/Full`（`0.6455–0.6696`）均未提升整体 20 日 AUC（`p_Holm >= 0.980`）。仅在 60 日 RankIC 上 `M9a/M9c`（`0.2203/0.2076`）微幅高于 `M0`（`0.2039`）。 |
| **Q5** | LLM 风险事件抽取质量是否已解决坍缩/量化/污染缺陷并达到独立金标准验收？ | **`PENDING_HUMAN_REVIEW`** | 所有自动化工程门控已全部通过（消除 `first_disclosure` 坍缩、精确引用 `81.3%–85.8%`、8B AWQ/NF4 一致率 `80.04%`、F4 匿名化一致率 `91.7%–98.3%`、重复率 `100%`）；但语义 F1 目前基于 `AUTO_RULE_SILVER`，按研究治理纪律必须待用户完成盲审金标准复核后方可定性。 |
| **Q6** | 修复后投影权重恢复缺陷后，风险控制模块在冻结 `B0_Prime` 上是否真实提升扣费后风险调整收益？ | **`SUPPORTED`** | 修复 A4 后实际退出率由 `3.03% → 88.96%`（剩余 `11.04%` 为 100% 真实跌停/停牌锁仓）；**`P2_Title_Rules_HardExcl`** 相对冻结 `B0_Prime` 取得 **`+66.1 bps/yr`**（`5.477% → 6.138%`）、**`IR +0.1500`**（`1.1806 → 1.3306`）、**`NW t = 3.308 (p = 0.0009)`**、5/6 年胜出、回撤与 CVaR5 同步改善。 |
| **Q7** | 现代语义风险模型（Embedding / LLM / 融合）在组合层是否相对简单确定性规则产生额外经济价值？ | **`REJECTED`** | 主阶梯 `P5–P8` 全部落后于 `P2`（`-39.5` 至 `-61.5 bps/yr`，`P8 vs P2 p=0.0134`）；探索性材质门控 `DIAG_MatGate60_*` 亦全部显著落后于 `P2`（`-41.7` 至 `-57.7 bps/yr`, `p <= 0.0046`）。简单实质风险规则全面胜出。 |
| **Q8** | 突发重大风险的日频事件触发覆盖层在真实 T+1 与跌停锁仓下是否优于双周被动调仓？ | **`WEAK_EVIDENCE`** | 方向在 `P3`（`5.678% → 5.790%`, `NW p: 0.1118 → 0.0185`）、`P2`（`6.138% → 6.293%`, `IR 1.3590`, `vs P0 p=0.0003`）与 `P8`（`5.501% → 5.678%`）上三线一致为正，80%+ 持仓实现首日卖出且仅增 `0.045x–0.068x` 换手；但日频相对双周的直接差值（`+11–14 bps/yr`）在 6 年样本内尚不够 `< 0.05` 显著（`P2_Daily vs P2 p=0.1834`）。 |
| **Q9** | 组合风控增益能否通过 11 项安慰剂测试并排除风格/Beta/换手/个股集中伪象？ | **`SUPPORTED`** | 全部 11 项安慰剂均被严格区分（同行业 `-0.050 IR`、同市值流动性 `-0.009 IR`、等换手预算仅 `+0.013 IR`、例行公告 `-0.067 IR`、延迟 10 日 `+0.012 IR`）；`P2` 直接规避风险股贡献 `+39.40 bps/yr`、Beta 择时仅 `+1.71 bps/yr`、Top-5 个股集中度 `11.32%`、风格偏移 `< 0.006z`、30bp 成本压力下仍领先 `+60.8 bps/yr`。 |
| **Q10** | 当前是否应启封 `2022–2025 TEXT_CONFIRM` 执行正式一次性文本确认实验？ | **`REJECTED`** | **当前继续严格封存 `2022–2025 TEXT_CONFIRM`！** 复杂 LLM / Embedding 风险选股模型在 DEV 上未战胜简单规则，严禁为 LLM 强行启封确认期。仅在经用户独立审批后，可将**唯一冻结的确定性规则候选 `B0_Prime + P2_Title_Rules_HardExcl`（及可选日频覆盖层）**作为超轻量级风控升级提交一次性确认验证。 |

---

## 三、研究局限性与诚实边界声明

1. **独立人工金标准尚未完成（`HUMAN_GOLD_PENDING`）**：160 篇分层风险评测集与 60 篇高分歧/高影响优先复核队列已完全就绪（[`f1_blind_human_review_worksheet_160.csv`](../../outputs/v3_research/t09/semantic_eval/f1_blind_human_review_worksheet_160.csv)、[`f1_priority_human_review_queue.csv`](../../outputs/v3_research/t09/semantic_eval/f1_priority_human_review_queue.csv) 与 [`f1_annotation_guidelines.md`](../../outputs/v3_research/t09/semantic_eval/f1_annotation_guidelines.md)），当前 F1 指标仍基于规则银标准，未冒充人工金标准。
2. **空/扫描件 PDF 流失**：1,653 篇目标下载中 157 篇（`9.5%`）为空文本/图片型 PDF（本地无 OCR 引擎），已在 `C3` 流失审计中完整披露并通过全量 4,256 公告无偏基准防止优胜幸存样本偏差。
3. **预训练知识污染边界**：尽管 `F4` 8 项实验表明 8B 模型不依赖简单公司名称/代码记忆（匿名化一致率 `91.7%–98.3%`）且因果响应金额与历史上下文反事实（`80%` 翻转），但对于 2013–2021 历史上著名重大暴雷事件，开源预训练权重中的隐式语义先验在理论上仍无法被 100% 彻底排除。
4. **组合实验仅覆盖 DEV WF `2016–2021`**：`2022–2025` 市场结构（微盘流动性冲击、注册制退市常态化、ST 规则收紧）尚未启封检验。

---

## 四、全部交付资产验收总览

- **11 份正式研究报告**（`docs/v3/TS_T09_*.md`，全部采用仓库相对路径，零本地绝对路径链接）：
  1. [`TS_T09_T08_Remediation.md`](TS_T09_T08_Remediation.md)
  2. [`TS_T09_Research_Protocol.md`](TS_T09_Research_Protocol.md)
  3. [`TS_T09_Risk_Corpus_and_PIT.md`](TS_T09_Risk_Corpus_and_PIT.md)
  4. [`TS_T09_Historical_Event_Retrieval.md`](TS_T09_Historical_Event_Retrieval.md)
  5. [`TS_T09_LLM_Risk_Extraction.md`](TS_T09_LLM_Risk_Extraction.md)
  6. [`TS_T09_Semantic_Evaluation.md`](TS_T09_Semantic_Evaluation.md)
  7. [`TS_T09_Incremental_Risk_Prediction.md`](TS_T09_Incremental_Risk_Prediction.md)
  8. [`TS_T09_Portfolio_Risk_Integration.md`](TS_T09_Portfolio_Risk_Integration.md)
  9. [`TS_T09_Robustness_and_Attribution.md`](TS_T09_Robustness_and_Attribution.md)
  10. [`TS_T09_Colab_Compute_Report.md`](TS_T09_Colab_Compute_Report.md)
  11. [`TS_T09_Final_Decision.md`](TS_T09_Final_Decision.md)（本报告）
  - 另附人工盲审标注指南：[`f1_annotation_guidelines.md`](../../outputs/v3_research/t09/semantic_eval/f1_annotation_guidelines.md)
- **7 大可复用模块**：`tscs_alpha/v3/{risk_events,risk_retrieval,risk_extraction,risk_features,risk_prediction,risk_portfolio,risk_evaluation}/`
- **14 张真实数据图表**：`outputs/v3_research/t09/figures/fig01..fig14.png`
- **52 项全量自动化回归测试**：`tests/test_v3_t06.py`、`test_v3_t07.py`、`test_v3_t08.py` 与 18 项 `test_v3_t09.py` 全部通过。

---

## 五、下一阶段（TS-T10）务实研究建议

基于本阶段“不神化大模型、尊重真实经济价值”的实证结果，且当前仍留有 **`52.72 CU`** 充裕算力，建议下一步分两条务实路径推进（均须经用户审批后再执行）：

1. **路径 A（高确定性量化基线升级 — 一次性确认验证）**：
   - 将 **`B0_Prime + P2_Title_Rules_HardExcl`**（及对照 `P2 + DailyOverlay_ProRata`）完全冻结，不引入任何额外超参数或 LLM 推理依赖，经用户批准后在 **`2022–2025`** 区间执行一次性正式确认测试，验证该零 GPU 成本的实质风险硬剔除风控模块在近四年注册制与退市新规环境下的样本外稳健性。
2. **路径 B（LLM 在真正存在信息不对称的“低关注度基本面长文本”上的高价值转向）**：
   - TS-T08（业绩预告）与 TS-T09（风险公告）两轮严格实验共同指向一个清晰的学术规律：**当公告标题本身已高信噪比揭示核心风险或数字时，中证 500 宽基组合不需要复杂 LLM 去“二次筛选”**。
   - 真正具备信息不对称且标题无法概括的金融文本在于：**年报/半年报 MD&A 管理层讨论与分析的跨期语义变化（*Lazy Prices* 范式）、审计关键事项与附注异常、机构调研纪要/业绩说明会问答、或面向集中持股/低换手信用防雷场景**。同时，用户可先利用已准备好的 60 篇优先盲审表完成低成本人工金标准抽检，彻底闭合 Q5。
