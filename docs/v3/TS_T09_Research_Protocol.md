# TS-CSNet V3.0 — TS-T09 前沿研究与实验预注册协议

> **文档状态**: FROZEN PREREGISTRATION（在检视任何 TS-T09 新增收益与组合结果之前冻结）  
> **基准提交**: `8953e17ec0e455885d9ceff6b42736cd9044cb7d`（分支 `ts/v3-t09-risk-intelligence`）  
> **数据边界**: 严格限定 DEV `2013-01-01`—`2021-12-31`（`2010`—`2012` 仅作因果历史预热；正式 Walk-Forward 对照区间 `2016`—`2021`）；`2022`—`2025 TEXT_CONFIRM` 严格封存；`2026` 严禁参与文本收益评估与调参。  
> **量化基线**: 冻结 `B0_Prime`（`B0_Prime_C_DeepEff_HardBeta`，详见 [TS_T07_Final_Decision.md](TS_T07_Final_Decision.md)）。  
> **机读配置**: [outputs/v3_research/t09/protocol/t09_preregistration.json](../../outputs/v3_research/t09/protocol/t09_preregistration.json)

---

## 一、核心研究问题与研究纪律

TS-T09 将研究重心聚焦至 **A 股中证 500 上市公司重大风险公告、金融长文本理解、PIT 历史事件动态演化及组合尾部风控**。在冻结 `B0_Prime` 选股排序与组合基础参数的前提下，逐层检验现代大语言模型（LLM）、长文本语义表示与历史事件检索，是否能够在**强结构化量价/基本面风险因子**、**公告标题规则**及**传统文本模型**之外提供稳定、可复现、扣除交易摩擦与锁仓限制后仍成立的增量风险信息。

### 非妥协研究红线
1. **绝不弱化竞争基准**：必须建立完整 `M0`（PIT 量价/波动/流动性/回撤/财务/V2 评分风险因子）与 `M1–M4`（标题规则、历史统计、标题/正文 TF-IDF），禁止仅对比无信息或极弱基准。
2. **绝不混淆事件理解与可交易收益**：事件分类准确、文本新颖度高或不可卖出锁仓期大跌，均不能等同于可交易 Alpha；主要预测目标强制锚定 **首次实际可卖出时点之后的 20 交易日超额尾部损失**（`avoidable_ex_20d <= -15%`）。
3. **严格时点与成熟边界**：任何训练/验证/降维/标准化/校准步骤均必须满足 `label_available_at <= training_cutoff`（精确交易日历计算，禁止自然日近似）；任何历史检索与事件状态均必须满足 `historical_published_at < current_decision_at`。
4. **欢迎并充分解释负面结果**：若最终证明简单规则或结构化风险因子优于复杂 LLM，将如实保留简单方案并给出严谨机理诊断，绝不为了项目进度强行引入大模型。

---

## 二、前沿文献核实与方法论迁移

以下文献均经过发表状态、研究结论与复现争议核实，直接指导 TS-T09 实验设计：

| 研究领域 | 核心文献 | 核实发表状态 | 核心发现与复现争议 | 直接迁移至 TS-T09 的实验设计 |
| :--- | :--- | :--- | :--- | :--- |
| 1. 媒体/文本情感与资产定价 | Tetlock (2007), *Giving Content to Investor Sentiment* | *Journal of Finance* 62(3), 已正式发表 | 媒体悲观词频预测短期下行与成交量放大，随后价格均值回归；奠定金融文本定量分析基础。 | 严格拆分公告后跳空反应（短期冲击）与首次可卖出后 5/10/20/60 日漂移，检验是否已充分定价或存在持续恶化。 |
| 2. 金融领域专有词典 | Loughran & McDonald (2011), *When Is a Liability Not a Liability?* | *Journal of Finance* 66(1), 已正式发表 | 通用词典将近 3/4 常规财务词（如 liability, cost, tax）误标为负面；金融语境必须使用领域语义规范。 | 构建 A 股风险公告专用实体/模板/非实质性排除规则（区分例行异动模板 vs 实质立案/违约/减值），并将规则作为强竞争基准 `M1/M2`。 |
| 3. 文本网络与语义距离 | Hoberg & Phillips (2016), *Text-Based Network Industries* | *Journal of Political Economy* 124(5), 已正式发表 | 基于 10-K 产品描述余弦相似度刻画动态企业关系，显著优于静态行业代码。 | 在 `TS-T09-D` 中以同公司历史公告的 BM25 与 Embedding 余弦距离定义 `textual_novelty` 与 `hist_semantic_distance`，量化公告增量信息。 |
| 4. 风险披露信息含量 | Campbell, Chen, Dhaliwal, Lu & Steele (2014), *Information Content of Mandatory Risk Factor Disclosures* | *Review of Accounting Studies* 19(1), 已正式发表 | 强制性风险因素披露反映真实系统/特质风险与信息不对称，且公司特异性风险词频比模板化提示更具定价意义。 | 在 `TS-T09-E` 中显式分离 `is_boilerplate`（模板化风险提示）与实质经营/流动性/持续经营冲击，并对例行模板设置安慰剂对照。 |
| 5. 公告变更与投资者反应不足 | Cohen, Malloy & Nguyen (2020), *Lazy Prices* | *Journal of Finance* 75(3), 已正式发表（早期为 NBER/SSRN） | 定期报告文本变化（新增/删除风险段落）显著预测未来异常收益与企业经营恶化，市场对文本增量更新存在持续反应不足。 | 核心支撑 **H2**：构建严格的 PIT 历史事件检索（`R0`—`R5`）与 8 状态事件生命周期，专门提取 `incremental_information` 与 `escalation_or_mitigation`。 |
| 6. 财务困境与尾部风险基准 | Campbell, Hilscher & Szilagyi (2008), *In Search of Distress Risk* | *Journal of Finance* 63(6), 已正式发表 | 结合过去收益、波动率、杠杆、盈利、现金与市值的动态模型可强力预测困境风险，且高困境风险股票未来收益偏低（困境溢价异象）。 | 直接构成强结构化竞争基准 **`M0`**（涵盖过去收益、波动、下行波动、历史最大回撤、流动性、市值、Beta、PIT 盈利/杠杆/现金流与公告频率），防止高估文本增量。 |
| 7. 文本灾难与企业级风险测度 | Manela & Moreira (2017), *News Implied Volatility*; Hassan et al. (2019), *Firm-Level Political Risk* | *JFE* 123(1) & *QJE* 134(4), 均已正式发表 | 高维 n-gram 回归与关键词频可捕捉宏观尾部担忧与企业级特定风险暴露，但需防范高维过拟合与年份集中。 | 在 `M3/M4` 中采用强正则化 Ridge/ElasticNet 词袋/TF-IDF 基准，并强制执行逐年稳定性、Leave-One-Year-Out（LOYO）与 2018 年集中度审计。 |
| 8. LLM 金融预测与复现警示 | Lopez-Lira & Tang (2023/2026), *Can ChatGPT Forecast Stock Price Movements?*; Kim, Muhn & Nikolaev (2024) | 前者已于 *JFE* 184 (2026) 正式发表；**后者已于 2025 年初因数据与代码复现不一致撤回** | 大模型在新闻情感上呈现统计预测性，但依赖静态历史数据集的 LLM 基本面分析研究暴露出严重的工程复现与泄漏脆弱性（Kim et al. 撤稿警示）。 | 禁止让 LLM 直接猜测未来股价或涨跌；仅允许 LLM 抽取可核验的客观风险事实与证据引用，金额/比例交由确定性 PIT 财务算子计算，并实施端到端自动化回归测试。 |
| 9. 预训练前瞻偏差与干扰效应 | Glasserman & Lin (2023), arXiv:2309.17322; Sarkar & Vafa (2024), *Lookahead Bias in Pretrained LMs* | 工作论文 / OpenReview 公开研究 | 预训练 LLM 同时面临记忆型前瞻偏差与公司名“干扰效应”（匿名化后样本内反而可能改善）；单纯提示词无法彻底消除时间泄漏。 | 在 `TS-T09-F4` 中构建 8 项有效变换污染与反事实测试集（企业/代码/时间匿名、主体对调、方向/金额反事实、历史移除/错配），并如实界定历史 DEV 无法完全排除预训练污染的研究边界。 |
| 10. 开源中文指令模型与结构化抽取 | Qwen2.5 / Qwen3 系列开源模型（`Qwen/Qwen3-4B-Instruct-2507`, `Qwen/Qwen2.5-7B-Instruct`, `Qwen/Qwen3-8B`） | Hugging Face 开源权重（Apache 2.0） | Qwen2.5-7B-Instruct 在严格 JSON 结构化抽取上成熟稳定；Qwen3-8B 支持 `enable_thinking=False` 快速结构化模式，可在 T4 14.5 GB 显存下以 4-bit NF4（`fp16` 计算）高效运行，需验证量化精度损失。 | 在 `TS-T09-F3` 中以 `Qwen3-4B-Instruct-2507` (fp16) 为基线，同 160 条评测集对比 `Qwen/Qwen2.5-7B-Instruct` (4-bit NF4) 与 `Qwen/Qwen3-8B` (4-bit NF4, non-thinking)，先实测质量、坍缩率与每千篇 CU 成本，再择优扩大全量 DEV。 |

---

## 三、预注册研究假设（H1—H6）

| 假设 ID | 核心陈述 | 经济机制 | 关键对照 | 主要判定统计量 | 拒绝 / 否定条件 |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **H1** | 风险公告正文相对于公告标题提供增量尾部风险预测信息 | 标题常呈模板化或仅披露程序事项，涉案金额、责任主体、冻结资产占比及持续经营风险隐含于正文中。 | 同事件样本上 `Body` / `Title+Body` vs `Title`（涵盖规则 `M4 vs M3` 与 Embedding `M5/M6`） | 主目标 `avoidable_ex_20d <= -15%` 的配对 ΔROC-AUC、ΔPR-AUC 及公司聚类/时间块 95% CI | 配对 ΔROC-AUC ≤ 0，或 95% CI 显著跨越 0 且跨年份/LOYO 不稳定（如仅由 2018 年单年驱动）。 |
| **H2** | 结合严格 PIT 历史公告的动态事件理解优于单篇静态公告理解 | 市场对首次披露、实质升级与程序性重复披露定价效率不同；缺乏历史上下文易导致状态坍缩（如 T08 `120/120 first_disclosure`）。 | 语义层：`R5(Hybrid)` / `R1` vs `R0` 的 `disclosure_stage` Macro-F1 与升级召回率；预测层：`M8` vs `M7`、`M2` vs `M1` | 语义层 Macro-F1 提升 ≥ 0.15 且消除单一类别坍缩；预测层配对 ΔROC-AUC 与 ΔPR-AUC | 注入 PIT 历史后仍无法消除状态坍缩，或预测层 `M8` 相对 `M7` 无正向改善。 |
| **H3** | LLM 结构化风险变量在尾部风险预测上超越传统规则、TF-IDF 与冻结 Embedding | 冻结向量对数字尺度、原被告主体与模板化免责声明敏感度不足，LLM 结合确定性财务算子可显式解构风险实质。 | 公共有效样本上 `M7` / `M8` vs `max(M1, M2, M3, M4, M5, M6)` | 主目标 `avoidable_ex_20d <= -15%` 配对 ΔROC-AUC（Holm 校正）、PR-AUC 与 Top-10%/20% Precision | `M7/M8` 未能以统计可信幅度超越最强简单规则或 TF-IDF/Embedding 基准。 |
| **H4** | 风险严重程度、新增信息与风险主体实质性可预测投资者真正可规避的尾部损失 | 即使剔除公告次日一字跌停/停牌造成的不可避免锁仓损失，重大基本面/信用/监管冲击仍引发中期持续重估。 | `M0–M9` 在 `avoidable_ex_20d <= -15%` 与 `ex_20d <= -15%`、以及锁仓前/解锁后分层的对比 | 主目标 ROC-AUC、PR-AUC、Calibration ECE、Brier Skill Score 及经济损失加权得分 | 解锁后 `avoidable_ex_20d` 预测能力接近随机（ROC-AUC ≤ 0.55 或 BSS ≤ 0），说明可预测部分主要来自不可交易锁仓期。 |
| **H5** | 严格语义风控模块可在控制换手、成本、行业偏离与 Beta 后改善冻结 `B0_Prime` 组合表现 | 避免或及时退出高尾部风险持仓可降低相对最大回撤与主动 CVaR，而不破坏原模型在中证 500 其余成分股上的排序能力。 | 修复 `A4` 严格风控语义后的 `P2–P8` vs `P0 (B0_Prime)`（双周及日频覆盖层，含 15/20/30bp 成本压力） | WF `2016–2021` 日度配对年化净超额差、ΔIR、ΔRelMaxDD、ΔActive CVaR5%、Newey-West t 及块 Bootstrap 95% CI | 严格执行 `HARD_EXCLUDE` / `FORCED_EXIT` 后净超额/IR 下降，或回撤/CVaR 改善完全被换手成本抵消，或全部收益集中于单一事件/年份。 |
| **H6** | 语义风险模型在组合层面相对简单公告规则与 11 项安慰剂对照具有真实额外经济价值 | 若收益来自真实语义风险识别而非机械降仓、降低 Beta 或剔除高波动股票，则 `P5–P8` 应超越 `P2/P3` 及所有匹配安慰剂。 | `P5/P6/P7/P8` vs `P2/P3` 及 11 项安慰剂（随机、同行业、同市值流动性、等换手、例行公告、打乱文本等） | 配对净超额差、ΔIR、规避损失 vs 再分配/Beta/风格归因净贡献 | 语义方案无法稳定超越 `P2/P3` 或未能跑赢同特征安慰剂/Beta 归因，则诚实否定语义组合增量。 |

---

## 四、统一数据口径、评价体系与候选规则

### 4.1 预测任务与成熟时间规范
- **主要预测目标（Primary Target）**：`y_avoidable_tail15 = 1[avoidable_ex_20d <= -15%]`，其中 `avoidable_ex_20d` 自首次实际可卖出开盘日 `t_first_sell` 起算至 `t_first_sell + 20` 交易日开盘，减同期中证 500 全收益基准（H00905）。
- **精确成熟时间**：`label_available_at_avoid20 = cal[t_first_sell + 20]`；`label_available_at_ex20 = cal[t0 + 20]`。任何训练折 `yr`（`yr ∈ {2016..2021}`）严格要求 `label_available_at <= f"{yr-1}-12-31"`。
- **次要预测目标**：`ex_20d <= -15%`、5/10/20/60 交易日超额收益、未来 20 日相对最大回撤、未来 20 日下行波动率、公告后连续跌停（≥2 日）风险；同时分解公告前已定价部分（pre-10d）、次日跳空损失（overnight gap）、不可卖出锁仓损失（lockup loss）与真正可规避损失（avoidable post-unlock loss）。

### 4.2 多层次竞争基准与组合候选
- **风险预测竞争阶梯（`M0`—`M9`）**：
  - `M0`：强 PIT 结构化量价与基本面风险因子（过去 5/20/60 日收益、20/60 日波动率、下行波动率、60 日最大回撤、20 日换手与 Amihud 流动性、log 流通市值、EWMA Beta、PIT 盈利/杠杆/经营现金流、过去 180 日公告频率、冻结 TS-CSNet A1 评分）。
  - `M1`：公告标题与类别确定性规则。
  - `M2`：标题规则 + PIT 历史风险统计（R1）。
  - `M3`：标题字符级 TF-IDF + 正则化线性模型（训练集内拟合词表与 IDF）。
  - `M4`：清洗正文字符级 TF-IDF + 正则化线性模型。
  - `M5`：`Qwen/Qwen3-Embedding-0.6B`（分块聚合，标题 / 正文 / 标题+正文）。
  - `M6`：`BAAI/bge-m3`（分块聚合，标题 / 正文 / 标题+正文）。
  - `M7`：单篇公告 LLM 结构化风险变量 + 确定性财务算子（无历史上下文）。
  - `M8`：PIT 历史检索增强 LLM 结构化风险变量 + 动态事件变化特征。
  - `M9`：强结构化风险因子（`M0`）+ 规则 + 语义风险变量融合模型。
- **组合风控候选（`P0`—`P8`）**：基于冻结 `B0_Prime` 与 `A4` 修复后的严格风控引擎，依次检验 `P0`（原 `B0_Prime`）、`P1`（T08 旧 `G5` 历史对照）、`P2`（标题规则）、`P3`（标题+历史事件变化）、`P4`（正文确定性规则）、`P5`（最优 Embedding）、`P6`（单篇 LLM）、`P7`（历史增强 LLM）、`P8`（结构化+语义融合）；依据 `TS-T09-G` OOF 预测表现锁定风控阈值，严禁对组合净值进行笛卡尔积网格搜索。

### 4.3 统计检验与多重检验控制
- 全部 ROC-AUC 使用精确并列安全 Mann-Whitney U 口径；PR-AUC 使用唯一阈值聚合 Average Precision。
- 主检验统一报告：点估计、**公司聚类 Bootstrap 95% CI（1,000 次）**、**3 个月时间块 Bootstrap 95% CI（1,000 次）**、逐年表现与 **Leave-One-Year-Out（LOYO）**、**Holm-Bonferroni** 族错误率校正 p 值，以及基于 Hanley-McNeil 方差的 **80% 功效最小可检测效应（MDE）**。

### 4.4 计算预算与随机种子
- **Colab 自主预算上限**：`<= 35.0 CU`（当前实时余额 `78.35 CU`，实验结束后剩余余额必须 `>= 43.35 CU`）。
  - Round A（全量 DEV 风险正文双 Embedding）：预计 `1.5–3.0 CU`
  - Round B（160 篇评测集 + 8 项污染测试多模型与检索消融）：预计 `4.0–9.0 CU`
  - Round C（胜出模型扩展至全量 DEV 风险 PDF 语料）：预计 `8.0–15.0 CU`
  - 预留重试/补充消融缓冲：剩余预算内，绝不超支。
- **固定随机种子**：`42`（模型训练与主 Bootstrap）、`101`（配对检验）、`2026`（安慰剂置换）。

### 4.5 最终裁决枚举与确认期准入门槛
对 Q1—Q10 均强制使用标准状态枚举：`{SUPPORTED, WEAK_EVIDENCE, INCONCLUSIVE, REJECTED, PENDING_DATA, PENDING_HUMAN_REVIEW}`。  
仅当满足以下全部条件时，才允许建议在下一阶段申请启封 `2022–2025 TEXT_CONFIRM`：
1. 语义模型在主目标 `avoidable_ex_20d <= -15%` 上以统计稳健方式（非单年集中驱动）超越 `M0` 与 `M1/M2`；
2. 人工金标准复核确认高影响字段不存在严重语义幻觉或类别坍缩；
3. 冻结组合候选在严格风控语义下于 WF `2016–2021` 显著改善风险调整净超额或尾部风险，且通过全部关键安慰剂与成本压力测试。
