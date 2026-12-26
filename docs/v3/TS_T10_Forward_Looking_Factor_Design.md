# TS-CSNet V3.0 — TS-T10 前瞻性金融语义因子体系与研究假设设计

**研究模块**：`TS-T10-D`（覆盖 D1–D7 体系化前瞻语义因子设计、D8 自主创新假设与严格证伪方案）  
**核心复用能力**：TS-T09 PIT 历史事件检索引擎（[`tscs_alpha/v3/risk_retrieval/__init__.py`](../../tscs_alpha/v3/risk_retrieval/__init__.py)）、TS-T08 PIT 真实季度财务算子库（`data/fundamentals_t08/research/pit_quarterly_operators_2009_2026.parquet`）、TS-T10 多源文本适配器（[`tscs_alpha/v3/text_sources/__init__.py`](../../tscs_alpha/v3/text_sources/__init__.py)）

---

## 一、设计总原则：从“标题事件过滤”转向“财报外前瞻经营质量 Alpha”

基于 TS-T06 至 TS-T09 复盘与 TS-T10-A 全球前沿文献（*Jha et al. 2024 NBER*; *Cheng et al. 2016/2019*; *Bowen et al. 2018*; *Gow et al. 2021*; *Cohen, Malloy & Nguyen 2020 JF*），TS-T10 前瞻性语义因子体系严格遵循五项设计准则：

1. **只提取结构化财务尚未入账的前瞻经营事实**：聚焦订单景气度、产能爬坡/投产阶段、产品客户验证/商业化进度、成本与毛利率展望、管理层问答回避以及跨期叙事/指引修正。
2. **显式区分陈述性质（Claim Nature）**：将所有文本信息划分为 `{REALIZED_FACT, BINDING_CONTRACT, MANAGEMENT_PLAN, CONDITIONAL_EXPECTATION, UNCERTAINTY_WARNING, INDUSTRY_GENERIC, PROMOTIONAL_BOILERPLATE}`，禁止把管理层宣传性乐观措辞等同于真实经营改善。
3. **强制一阶差分（Delta / Revision）优先于静态水平**：通过 PIT 历史文档检索，提取**相对于同一企业前期调研、前期年报 MD&A 与前期公告的新增信息、预期修正与延期/矛盾信号**。
4. **两阶段严格验证**：先检验对**未来独立季度真实经营结果**（下一独立季度营收增速 `next_q_rev_yoy`、扣非净利润增速 `next_q_deduct_np_yoy`、毛利率变动 `next_q_gm_chg`、经营现金流质量与经营下行风险）的增量预测力，再检验控制冻结 TS-CSNet A1 得分、结构化财务与风格后的股票收益定价滞后（`5/20/60d` 超额收益与 Partial RankIC）。
5. **严禁伪造外部事实**：绝不允许 LLM 依据预训练记忆猜测未来股价或编造未在原文出现的客户/供应商名单；每项关键提取必须附带可精确回溯的原文引文证据（`evidence_quotes`）。

---

## 二、七大核心前瞻语义因子设计（D1–D7）

| 编号 | 因子名称与英文 | 核心适用语料 | LLM 需攻克的语义难点（规则/词典为何失效） | 结构化输出变量与确定性金融算子 | 主要经济检验目标 |
|---|---|---|---|---|---|
| **D1** | **订单与需求景气度**<br>Demand & Order Momentum | 机构调研问答（S1）、经营合同/中标公告（S2） | 区分**确定在手订单 vs 意向框架协议**、**客户补库 vs 去库**、**需求强但受交付/缺芯制约**、以及否定与转折句（“虽订单饱满但毛利承压”） | `demand_trend` (`-2..+2`)、`order_visibility_qtrs`、`order_binding_nature`、`delivery_bottleneck`、`pricing_margin_outlook`；结合 `contract_amount / PIT_ttm_revenue` | 未来 1–2 独立季度营业收入同比增速与毛利率变化 |
| **D2** | **产品商业化进度与跃迁速度**<br>Product Commercialization Progress | 机构调研问答（S1）、产能/投产/认证公告（S2） | 必须做**同产品线实体对齐**，识别 7 级生命周期跃迁（`R&D → Sample → Customer_Eval → Certified → Small_Batch → Mass_Prod → Scale_Rev`），区分试生产与正式放量、避免混淆不同业务线 | `product_entity`、`commercialization_stage` (0–6)、`stage_transition_vs_prior` (`accelerated / on_track / stalled / delayed / cancelled`)、`capacity_utilization_dir` | 未来 2 独立季度营收增长加速度、存货/在建工程转固转化率 |
| **D3** | **管理层经营指引与预期修正**<br>Management Guidance Revision | 连续多期机构调研（S1 链）、年报展望（S3） | 必须联合阅读**当前文档 + 同公司历史 PIT 调研/年报**，捕捉隐蔽下调（如“由全年 30% 目标改为力争稳健增长”或时间节点由 Q2 顺延至下半年） | `guidance_direction` (`upward_rev / reaffirmed / soft_downgrade / hard_downgrade / withdrawn / none`)、`capex_plan_change`、`guidance_specificity` | 未来独立季度营收与扣非净利意外、公告后 20/60 日超额收益漂移 |
| **D4** | **管理层可信度与承诺兑现能力**<br>Management Credibility & Execution | 多期机构调研链（S1）+ 事后已到期 PIT 季报/后续公告 | 严格 PIT 边界：**历史时点仅评估已到期且结果已公开的历史承诺**，未到期承诺计为 `PENDING`、缺证据计为 `UNVERIFIABLE`，严禁事后倒推 | `prior_commitment_matched`、`delay_count_pit`、`over_optimism_flag`、`contradiction_with_prior` | 管理层可信度折价对当前乐观陈述的交互调节效应（*Rogers & Stocken 2005*） |
| **D5** | **管理层问答信息质量与回避度**<br>Management Answer Informativeness | 机构调研问答对 `(Q, A)`（S1） | 传统情感词典对礼貌性空话给出正面分；必须由 LLM 联合阅读提问与回答，识别**答非所问、避实就虚、过度模板化 vs 提供可核验量化证据**，同时区分合法合规保密（如静默期未披露财报数字）与刻意回避 | `direct_answer_ratio`、`evasiveness_score` (`0..3`)、`quant_evidence_density`、`boilerplate_deflection_flag`、`negative_q_deflection` | 未来经营下行风险、扣非利润下修与负向超额收益（*Gow et al. 2021 JAR*） |
| **D6** | **年报/半年报 MD&A 跨期叙事创新**<br>Narrative Innovation (*Lazy Prices*) | 100% 沪深均衡覆盖的连续年报/半年报 MD&A（S3） | 纯文本相似度（*Lazy Prices* Jaccard/Cosine）无法区分“积极扩产导致的高变动”与“需求恶化/竞争加剧/减值风险新增导致的高变动”；用 LLM 定向解读跨期**纯新增与删除段落** | `mda_jaccard_change`、`mda_novel_sent_ratio`（确定性算子）+ LLM `narrative_shift_polarity`、`new_risk_pressure`、`new_growth_driver`、`cost_competition_stress` | 未来 1–4 季度经营盈利恶化/改善与 60 日中长期收益（覆盖 100% 沪深中证 500！） |
| **D7** | **产业链信息传导**<br>Supply Chain Information Spillover | 年报具名大客户/供应商披露 + 上下游调研/经营公告 | 必须先实测 A 股年报前五大客户**真实具名率**（严禁当前关系反推或模型凭记忆编造），仅在经 PIT 原文核验的具名实体关系上构建传导边 | `pit_verified_customer_entity`、`spillover_demand_shock`（依赖 TS-T10-B6 具名率审计决定是否立项） | 下游大客户需求/扩产冲击对上游中证 500 供应商未来季度的滞后预测 |

---

## 三、自主提出的创新研究假设（D8）

结合中国 A 股独特的披露制度与 TS-T10-B 实测发现，独立提出两项超越常规文献清单的新研究假设：

### 自主假设 H-T10-N1：**调研问答“量化具体度 × 非回避度”与结构化盈利趋势的交互效应（Specificity-Weighted Forward Signal）**
- **经济学机制**：*Cao et al. (2023 RFS)* 指出管理层面对机读分析时会策略性使用空洞乐观词汇；但在面对专业买方机构的现场连续追问时，真正处于景气上行期的企业管理层倾向给出可核验的产能利用率、订单排期、客户验证节点与成本拆分，而基本面承压的企业往往以宏观套话和“请关注后续公告”回避具体数字（*Gow et al. 2021* + *Bowen et al. 2018* 综合机制）。
- **为何传统结构化数据难以捕获**：结构化季报只反映过去已确认收入，且调研频次本身混杂着热门主题炒作噪音；简单词典和 TF-IDF 会将宣传性套话误判为高景气。
- **LLM 独特价值与证伪方式**：令 LLM 分别输出 `forward_outlook_polarity` 与 `evasiveness_score` / `evidence_specificity`，构建复合因子 `S_spec = polarity × (1 - evasiveness_norm) × specificity_weight`。若 `S_spec` 在控制 `B0`（PIT 财务+量价）、调研频次和 `B1/B2/B3` 传统文本基准后，对未来独立季度营收/扣非利润增速及 20/60 日超额收益仍无增量（Partial RankIC `<= 0` 或被 `B0` 完全吸收），即明确证伪。

### 自主假设 H-T10-N2：**沪深全覆盖“MD&A 跨期新增段落语义极性”（Directional *Lazy Prices* for CSI 500）**
- **经济学机制**：深交所《投资者关系活动记录表》存在严重的**深强沪弱**制度覆盖失衡（沪市 2013–2021 几乎空白），直接用于沪深均衡的中证 500 指数增强会导致半数成分股长期缺失信号。相反，年报/半年报 MD&A 覆盖 **100% 沪深两市中证 500 成分股**。传统 *Lazy Prices*（*Cohen et al. 2020 JF*）仅测量未定向的文本相似度，将“新项目投产扩产导致的叙事变化”与“客户流失、竞争恶化、减值预警导致的叙事变化”混为一谈。
- **LLM 独特价值与证伪方式**：先用确定性 3-gram 重叠算子剥离掉 70%–85% 逐年照抄的固定模板文本，**仅将纯新增段落（`novel_excerpt`）与删除段落（`deleted_excerpt`）输入 LLM**（单篇成本降低 80%，聚焦真正的新增信息！），提取方向性基本面变化因子。以纯 *Lazy Prices* 相似度（`B1`）、TF-IDF（`B2`）、`BGE-M3`（`B3`）与强结构化 `B0` 为竞争基线；若 LLM 方向性解读无法在未来独立季度基本面变化或收益预测上超越未定向相似度与 `B0`，则客观证伪。

### 自主假设 H-T10-N3（开放式数据源 B5）：**股权激励考核目标“雄心度 vs 历史经营基线”（Binding KPI Ambition Gap）**
- **经济学机制**：A 股《股权激励计划（草案）》设定了具有真实经济约束的 1–3 年营收/扣非净利润归属考核增长门槛，属于管理层用真金白银背书的公开前瞻指引（覆盖沪深两市）。但门槛过低属于“福利式激励”，门槛远超历史趋势与产能现实则可能反映激进画饼或真实订单拐点。
- **验证边界**：需先在 `TS-T10-B6` 中审计真实历史事件数与每年截面覆盖密度（若每年中证 500 仅触发数十起，则属于高信噪比低频事件因子而非全截面主因子）。

---

## 四、TS-T10-E 三个 Pilot 实验预注册映射

依据上述因子设计，结合 `TS-T10-B` 实测可得性，锁定以下三项互补的 Pilot 实证任务（严格控制总 Colab 消耗 `<= 12.0 CU`）：

1. **Pilot A（单篇机构调研深度前瞻抽取，`N ≈ 300–400` 篇 DEV 真实 IR PDF）**：检验 `D1`（订单需求）、`D2`（商业化/产能阶段）、`D5`（管理层问答回避度与证据具体度）及自主假设 `H-T10-N1`；对照 `B0`（结构化财务+量价+调研频次）、`B1`（确定性规则）、`B2`（TF-IDF）、`B3`（`BGE-M3`）与多模型 LLM（`Qwen3-8B-AWQ` vs 更新/更强候选模型）。
2. **Pilot B（多期 PIT 历史检索增强调研演化，`N ≈ 200–300` 条同公司多期链）**：对比 `B4`（单篇调研 LLM）vs `B5`（严格 PIT 历史同公司前期调研上下文增强 LLM），检验 `D2/D3/D4`（预期修正、商业化阶段跃迁、延期/矛盾与新增信息增量）。
3. **Pilot C（100% 沪深均衡年报 MD&A 跨期增量 *Directional Lazy Prices*，`N ≈ 120–160` 组连续年报配对）**：对比纯 *Lazy Prices* 相似度（`B1`）、TF-IDF（`B2`）、`BGE-M3`（`B3`）、强结构化 `B0` 与 LLM 定向跨期增量抽取（`H-T10-N2`），验证在 100% 沪深均衡中证 500 股票池上的基本面预测力与跨所无偏性！
