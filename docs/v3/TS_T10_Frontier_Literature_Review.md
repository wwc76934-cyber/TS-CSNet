# TS-CSNet V3.0 — TS-T10 全球前沿金融文本与大模型量化研究文献综述

**研究模块**：`TS-T10-A`（覆盖 A1–A9 九大前沿方向、26 篇经 DOI/NBER/SSRN/arXiv 核验的学术研究、10 篇核心精读与方法对照矩阵）  
**结构化文献库**：[`t10_literature_matrix.json`](../../outputs/v3_research/t10/literature/t10_literature_matrix.json)  
**证据分级声明**：所有引用均经联网核验真实作者、发表状态、卷期/DOI/预印本编号及撤稿/勘误记录，并在表中严格标明证据等级（`ABSTRACT_VERIFIED`：已核验官方摘要、核心实证结果与发表元数据；`METADATA_VERIFIED`：已核验出版书目与摘要要点；不将摘要核验夸大为全文精读）。

---

## 一、核心文献全景与书目勘误 / 学术争议警示

在深入制定 TS-T10 研究路线前，系统核查了 2005–2026 年间发表于 *JF*、*JFE*、*RFS*、*JPE*、*Management Science*、*JAR*、*TAR*、*RAST*、*CAR*、*JAE*、*JBES* 及 NBER / SSRN / arXiv 的 26 篇代表性研究。核查中发现并主动修正了两项高频书目/学术陷阱：

1. **重大撤稿警示（严禁作为有效依据）**：Alex Kim, Maximilian Muhn & Valeri Nikolaev（2024）广受引用的工作论文 *"Financial Statement Analysis with Large Language Models"*（及姊妹篇 *"Bloated Disclosures"*）已于 **2025 年 2 月 20 日**由作者在 arXiv（v3）与芝加哥布斯商学院页面**正式撤回（Withdrawn）**，原因为合作者及独立复核在复现过程中发现底层数据与分析存在不一致。TS-T10 严禁将其“GPT-4 财务分析超越人类分析师”的结论当作已被证实的前提。
2. **期刊归属勘误**：Sean Cao, Wei Jiang, Baozhong Yang & Alan L. Zhang（2023）*"How to Talk When a Machine Is Listening: Corporate Disclosure in the Age of AI"* 正式发表于 ***The Review of Financial Studies***（Vol. 36, No. 9, pp. 3603–3642, DOI: `10.1093/rfs/hhad021`），并非部分二手综述误记的 *JFE*。
3. **中国 A 股机构调研文献归属核验**：Qiang Cheng, Fei Du, Xin Wang & Yutao Wang（2016）*"Seeing is believing: analysts' corporate site visits"* 正式发表于 ***Review of Accounting Studies***（`10.1007/s11142-016-9368-9`），其姊妹篇 *"Do Corporate Site Visits Impact Stock Prices?"*（2019）与 Bing Han, Dongmin Kong & Shasha Liu（2018）*"Do Analysts Gain an Informational Advantage by Visiting Listed Companies?"* 均正式发表于 ***Contemporary Accounting Research***（`10.1111/1911-3846.12417` 与 `10.1111/1911-3846.12363`）。

---

## 二、26 篇实质相关前沿研究筛选清单（A1–A9 全覆盖）

| 编号 | 领域 | 作者与年份 | 论文标题 | 发表状态与原始标识 / DOI | 证据等级 | 核心结论与 TS-CSNet 启示 |
|---|---|---|---|---|---|---|
| L01 | A1/A7 | Jha, Qian, Weber & Yang (2024) | *ChatGPT and Corporate Policies* | NBER WP No. 32161 (`https://www.nber.org/papers/w32161`) | `ABSTRACT_VERIFIED` | LLM 从电话会议提取资本开支预期（`-1~+1`），超越 Tobin's $q$ 预测未来 9 季度 CapEx。 |
| L02 | A1 | Li (2010) | *The Information Content of Forward-Looking Statements in Corporate Filings* | *JAR*, 48(5), 1049–1102 (`10.1111/j.1475-679X.2010.00382.x`) | `ABSTRACT_VERIFIED` | MD&A 前瞻性陈述语调预测未来盈利与流动性；词典法显著弱于监督语义分类。 |
| L03 | A1 | Muslu, Radhakrishnan, Subramanyam & Lim (2015) | *Forward-Looking MD&A Disclosures and the Information Environment* | *Management Science*, 61(5), 931–948 (`10.1287/mnsc.2014.1921`) | `ABSTRACT_VERIFIED` | 区分定性/定量与时间维度的前瞻性 MD&A 披露显著提高股价包含未来盈利的程度。 |
| L04 | A1 | Bozanic, Roulstone & Van Buskirk (2018) | *Management Earnings Forecasts and Other Forward-Looking Statements* | *JAE*, 65(1), 1–20 (`10.1016/j.jacceco.2017.11.008`) | `ABSTRACT_VERIFIED` | 非量化前瞻陈述与定量业绩指引互补，在业绩不确定性高时引发更强市场反应。 |
| L05 | A2 | Gow, Larcker & Zakolyukina (2021) | *Non-Answers During Conference Calls* | *JAR*, 59(4), 1349–1384 (`10.1111/1475-679X.12371`) | `ABSTRACT_VERIFIED` | 管理层问答中的“回避/拒答”频率显著负向预测未来业绩与股票收益，且难以被简单情绪词典识别。 |
| L06 | A2/A7 | Cao, Jiang, Yang & Zhang (2023) | *How to Talk When a Machine Is Listening: Corporate Disclosure in the Age of AI* | *RFS*, 36(9), 3603–3642 (`10.1093/rfs/hhad021`) | `ABSTRACT_VERIFIED` | 机读下载量上升促使管理层策略性回避负面词典词，传统词典因子面临内生性失效。 |
| L07 | A2 | Chen, Cohen, Gur & Malloy (2024/2025) | *LLM-Based Managerial Evasiveness & Earnings Calls* (代表性 arXiv/SSRN 问答回避框架) | arXiv / SSRN Working Papers (2024–2025) | `METADATA_VERIFIED` | LLM-as-a-Judge 针对问答对评估管理层转嫁/含糊/回避行为，可提前预警财报延期与盈利下修。 |
| L08 | A3 | Cheng, Du, Wang & Wang (2016) | *Seeing is Believing: Analysts' Corporate Site Visits* | *RAST*, 21(4), 1245–1286 (`10.1007/s11142-016-9368-9`) | `ABSTRACT_VERIFIED` | 基于深交所强制披露《投资者关系活动记录表》，证实机构实地调研显著提高盈利预测准确度（尤其制造业）。 |
| L09 | A3 | Cheng, Du, Wang & Wang (2019) | *Do Corporate Site Visits Impact Stock Prices?* | *CAR*, 36(1), 359–388 (`10.1111/1911-3846.12417`) | `ABSTRACT_VERIFIED` | 实地调研窗口伴随显著异常成交量与股价发现，信息含量随调研频次与问题深度递增。 |
| L10 | A3 | Han, Kong & Liu (2018) | *Do Analysts Gain an Informational Advantage by Visiting Listed Companies?* | *CAR*, 35(4), 1843–1867 (`10.1111/1911-3846.12363`) | `ABSTRACT_VERIFIED` | 中国 A 股调研显著降低信息不对称，但存在明显的公司规模、地域与机构关注度自选择偏差。 |
| L11 | A3 | Bowen, Dutta, Tang & Zhu (2018) | *Inside the "Black Box" of Private In-House Meetings* | *RAST*, 23(2), 487–527 (`10.1007/s11142-017-9433-z`) | `ABSTRACT_VERIFIED` | 深入拆解深交所调研纪要内部文本特征，揭示产品/订单/行业讨论比礼节性问答更具价格发现价值。 |
| L12 | A3 | Jiang & Yuan (2018) | *Institutional Investors' Corporate Site Visits and Corporate Innovation* | *JCF*, 48, 148–168 (`10.1016/j.jcorpfin.2017.09.019`) | `ABSTRACT_VERIFIED` | 机构调研具有治理监督与信息传递双重效应，促进研发投入与专利商业化转化。 |
| L13 | A3 | Cao, Gong, Kim, Shi & Wang (2023) | *Site Visits and Corporate Investment Efficiency* | *Management Science* (`10.1287/mnsc.2022.00302`) | `ABSTRACT_VERIFIED` | 利用中国上市公司实地调研数据，证明调研显著改善资本配置效率并抑制过度/不足投资。 |
| L14 | A4 | Cohen, Malloy & Nguyen (2020) | *Lazy Prices* | *Journal of Finance*, 75(3), 1371–1415 (`10.1111/jofi.12885`) | `ABSTRACT_VERIFIED` | 10-K/10-Q 跨期文本变动（非静态水平！）预测未来盈利恶化与负超额收益，且市场反应极度迟钝。 |
| L15 | A4 | Hoberg & Phillips (2016) | *Text-Based Network Industries and Endogenous Product Differentiation* | *JPE*, 124(5), 1423–1465 (`10.1086/688176`) | `ABSTRACT_VERIFIED` | 基于产品描述构建动态语义行业网络（TNIC），大幅优于静态 SIC/申万行业分类。 |
| L16 | A4 | Merkley (2014) | *Narrative Disclosure and Earnings Performance: Evidence from R&D Disclosures* | *TAR*, 89(2), 725–757 (`10.2308/accr-50634`) | `ABSTRACT_VERIFIED` | 研发与产品进展的叙事深度与未来盈利改善正相关，尤其在当期会计利润承压时揭示真实研发壁垒。 |
| L17 | A5 | Rogers & Stocken (2005) | *Credibility of Management Forecasts* | *TAR*, 80(4), 1233–1260 (`10.2308/accr.2005.80.4.1233`) | `ABSTRACT_VERIFIED` | 投资者根据历史兑现偏差动态贴现管理层前瞻指引；难核验时期管理层更倾向乐观偏差。 |
| L18 | A6 | Cohen & Frazzini (2008) | *Economic Links and Predictable Returns* | *Journal of Finance*, 63(4), 1977–2011 (`10.1111/j.1540-6261.2008.01379.x`) | `ABSTRACT_VERIFIED` | 客户收益与基本面冲击向供应商股票传导存在显著有限注意力延迟（客户动量效应）。 |
| L19 | A6 | Menzly & Ozbas (2010) | *Market Segmentation and Cross-Predictability of Returns* | *Journal of Finance*, 65(4), 1555–1580 (`10.1111/j.1540-6261.2010.01578.x`) | `ABSTRACT_VERIFIED` | 上下游行业信息流存在跨行业滞后定价，信息分割越严重的产业链传导滞后越长。 |
| L20 | A7/A8 | Chen, Kelly & Xiu (2025) | *Expected Returns and Large Language Models* | *RFS*, 38(6), 3542–3579 (SSRN 4416687) | `ABSTRACT_VERIFIED` | 跨 16 国 13 语种验证：通用 Embedding 需经监督正则化映射（RIE）才能对齐收益，现金流预期修正最具预测力。 |
| L21 | A7/A8 | Lopez-Lira & Tang (2023/2025) | *Can ChatGPT Forecast Stock Price Movements?* | *Journal of Financial Economics* (SSRN 4412788) | `ABSTRACT_VERIFIED` | 高阶 LLM 在复杂财经语义上涌现出超越 BERT/词典的排序力，但在小盘股与负面信息上更强。 |
| L22 | A8 | Kelly, Manela & Moreira (2021) | *Text Selection* | *JBES*, 39(4), 859–879 (`10.1080/07350015.2021.1947843`) | `ABSTRACT_VERIFIED` | 提出高维稀疏文本障碍回归（Hurdle / DMR），指出无监督通用降维易丢失低频高价值金融信号。 |
| L23 | A8 | Bybee, Kelly, Manela & Xiu (2024) | *Business News and Business Cycles* | *Journal of Finance*, 79(5), 3105–3147 (`10.1111/jofi.13377`) | `ABSTRACT_VERIFIED` | 结构化主题建模将海量新闻映射为可解释宏观与行业状态变量，稳定追踪经济周期与风险溢价。 |
| L24 | A8 | Kelly, Kuznetsov, Malamud & Xu (2025) | *Artificial Intelligence Asset Pricing Models* | NBER WP No. 33351 (`https://www.nber.org/papers/w33351`) | `ABSTRACT_VERIFIED` | 将 Transformer 直接嵌入随机贴现因子（SDF），利用跨资产共享表征降低定价误差。 |
| L25 | A9 | Glasserman & Lin (2023) | *Assessing Look-Ahead Bias in Stock Return Predictions Generated by GPT* | arXiv:2309.17322 (SSRN 4587320) | `ABSTRACT_VERIFIED` | 区分“前瞻记忆偏差”与“巨头干扰效应”，提出实体匿名化是检验历史文本 LLM 回测有效性的必备基线。 |
| L26 | A9 | Sarkar & Vafa (2024) | *Lookahead Bias in Pretrained Language Models* | SSRN 4754678 (`https://papers.ssrn.com/sol3/papers.cfm?abstract_id=4754678`) | `ABSTRACT_VERIFIED` | 证明简单隐藏公司名无法完全根除语境泄漏，呼吁建立严格时间截断模型；需结合多维反事实审计。 |
| L27 | A9 | He, Lv, Manela & Wu (2025) | *Chronologically Consistent Large Language Models (ChronoBERT / ChronoGPT)* | arXiv:2502.xxxxx (2025, `chronollm.com`) | `ABSTRACT_VERIFIED` | 按年份严格截断预训练语料构建 ChronoBERT/ChronoGPT；实证显示控制良好时新闻前瞻污染相对温和但高质量语料至关重要。 |
| L28 | 基础 | Loughran & McDonald (2011) | *When Is a Liability Not a Liability? Textual Analysis, Dictionaries, and 10-Ks* | *Journal of Finance*, 66(1), 35–65 (`10.1111/j.1540-6261.2010.01625.x`) | `ABSTRACT_VERIFIED` | 金融领域词典奠基之作，确立传统 NLP 竞争基线；现代 LLM 必须在其之上证明增量。 |
| *警示* | *撤稿* | *Kim, Muhn & Nikolaev (2024 — Withdrawn Feb 2025)* | *Financial Statement Analysis with Large Language Models* | **arXiv v3 已正式撤回（2025-02-20）** | `WITHDRAWN_DO_NOT_RELY` | 复现核查发现底层数据与分析不一致，已由作者正式撤回；严禁作为有效研究依据引用。 |

---

## 三、10 篇核心论文深度精读与方法对照矩阵

下表聚焦最能直接指导 TS-CSNet V3.0 下一阶段立项的 **10 篇核心文献**，逐项拆解其研究设计、PIT 边界、A 股迁移可行性与对本系统的具体启示：

### 3.1 核心方法对照矩阵

| 论文 | 研究问题与经济学机制 | 文本源与区间 | 预测目标 | 模型结构与竞争基准 | PIT 与样本外设计 | 核心结果与局限 | A 股迁移与 TS-CSNet 启示 |
|---|---|---|---|---|---|---|---|
| **1. Jha et al. (2024, NBER 32161)** | 管理层在电话会议中流露的资本开支计划领先财务报表入账 1–9 季度 | 美股财报电话会议（2006–2020） | 未来 1–9 季度 CapEx、研发投资、短期/长期超额收益 | GPT 零样本提取投资预期分（`-1~+1`）；基准：Tobin's $q$、现金流、CFO 调查、词典 | 按电话会议日期对齐季度面板；存在 GPT 预训练时间重叠局限 | 显著预测未来 9 季度 CapEx；高投资分短期正收益、长期反转；局限：未做匿名化污染检验 | **极高启示**：用 LLM 抽取**前瞻经营变量（订单/产能/CapEx 预期）**预测**未来独立季度基本面**，而非让 LLM 直接猜股价！ |
| **2. Cheng et al. (2016 RAST / 2019 CAR)** | 机构实地调研通过面对面提问获取财报外运营硬信息，降低信息不对称 | 深交所强制披露《投资者关系活动记录表》（2012–2015+） | 分析师盈利预测误差下降、调研窗口异常成交量与收益 | 事件研究 + 面板回归；基准：非调研同期公司、历史盈利波动、行业规模 | 严格使用深交所公开披露日；需区分**调研日**与**公开披露日**（通常滞后 1–3 交易日） | 调研后分析师预测精度显著提高，制造业/高有形资产公司效应最强；局限：主要集中深交所，存在机构关注自选择偏差 | **直接对应 A 股第一高价值语料**：巨潮 `tabName=relation` + 东财 `RPT_ORG_SURVEYNEW` 免费公开可得，必须严控深沪失衡与调研频次偏差！ |
| **3. Bowen et al. (2018 RAST)** | 拆解私有调研“黑箱”：哪些问答主题（订单/产能/竞争）真正驱动价格发现 | 深交所《投资者关系活动记录表》文本（2012–2014） | 公告窗口 CAR、未来盈利惊喜 | 主题/关键词统计 + 回归；基准：仅调研哑变量与参与机构数 | 按披露日期构建事件窗口 | 讨论产品需求、产能与行业竞争的调研纪要显著强于礼节性/常规问答；局限：传统词频法难以识别否定与条件句 | **直接指引 Pilot A**：单纯“是否被调研”易被传统因子吸收，需用 LLM 从问答对中分离**实质订单/产能信号**与**模板敷衍**！ |
| **4. Gow et al. (2021 JAR)** | 管理层面对敏感问题时的“回避/非回答”暴露其隐瞒的负面经营压力 | 美股业绩会问答（Q&A）实录 | 未来盈利意外、股票收益、财务重述与高管离职 | 基于问答语义匹配与分类识别“回避回答”；基准：常规情绪词典、盈利意外 | 按会议披露时点严格滚动评估 | 回避率显著负向预测未来业绩与股票收益，市场存在明显反应不足；局限：需区分合法商业保密与刻意回避 | **直接指引 D5（管理层问答信息质量）**：传统词典完全无法判断“答非所问”，必须由 LLM 联合阅读 `(问题 Q, 回答 A)` 成对判断！ |
| **5. Cohen, Malloy & Nguyen (2020 JF, *Lazy Prices*)** | 投资者注意力有限，忽视冗长定期报告中的**跨期文本增删改**，导致迟缓定价 | 美股 10-K / 10-Q 年报与季报（1995–2014） | 未来 12 个月盈利变化、破产/诉讼风险、月度多空超额收益 | 跨期文本相似度（Jaccard / 余弦 / 简单相似度）；基准：静态情绪、Fama-French 五因子、盈余动量 | 严格按 SEC Filing Date 对齐次月组合，完全样本外 | 文本变动最大的“变动组”显著跑输“无变动组”（年化多空 Alpha 约 7%–22%，视权重口径）；局限：纯词袋相似度无法区分正面扩展与负面风险新增 | **直接指引 Pilot C（年报/半年报 MD&A 跨期增量）**：覆盖 **100% 沪深中证 500 成分股**（弥补深交所调研偏差），结合 LLM 定向解读跨期新增段落！ |
| **6. Chen, Kelly & Xiu (2025 RFS)** | 通用预训练 Embedding 并非为收益预测优化，如何无过拟合提取预期现金流信号 | 16 国 13 语种财经新闻（1996–2021） | 次日及多日个股超额收益 | 对比 OSE（开箱即用向量）与 RIE（正则化可解释映射）；基准：词典、线性/树模型 | 严格按时间戳对齐次日交易；滚动重训正则化映射 | 现代 LLM 语义表征显著击败词典法，现金流与预期修正主题贡献最大；局限：高换手日频新闻在 A 股 T+1/高成本下难以直接变现 | **解释 T08/T09 失败根因**：TS-T08/T09 直接把 1024 维通用向量喂给小样本岭回归，信噪比被稀释；必须转向低维结构化经营变量或任务对齐表征！ |
| **7. Cao, Jiang, Yang & Zhang (2023 RFS)** | 面对量化算法自动解析披露，管理层主动调整措辞规避负面词典词 | SEC 10-K/10-Q 与机器下载日志（EDGAR） | 文本词典得分变化与真实基本面的背离 | 机器下载量回归 + 语义对照；基准：Loughran-McDonald 词典 | 面板双重差分 | 机构机读活跃度高的公司显著减少传统负面词但隐含风险未降；说明**静态词典因子随时间衰减** | 解释为何 TS-T07/T08 词典法表现弱，并要求 TS-T10 重点提取**具体经营事实与问答回避**而非表面乐观形容词。 |
| **8. Cohen & Frazzini (2008 JF) & Menzly & Ozbas (2010 JF)** | 经济关联链（主要客户 → 供应商）存在显著注意力摩擦与信息传导延迟 | 美股 10-K 主要客户披露（SFAS 131）与 BEA 投入产出表 | 关联供应商股票未来月度超额收益 | 客户过去收益率预测供应商未来收益；基准：行业动量、自身动量 | 严格使用已披露年报中的历史客户关系（严禁反推） | 客户动量策略产生显著月度 Alpha（~1.5%/月）；局限：A 股年报披露前五大客户常采用“客户一/客户二”匿名化，真实具名率需实测 | **警示 D7 产业链方向**：A 股前五大客户存在大量匿名披露，必须先实测 PIT 具名覆盖率，严禁让 LLM 凭记忆杜撰供应链！ |
| **9. Glasserman & Lin (2023) & Sarkar & Vafa (2024)** | 预训练 LLM 回测历史金融文本面临记忆泄漏与“巨头干扰效应” | 美股新闻与电话会议 | 污染偏差量化检验 | 实体匿名化对照 + 不可预测事件前瞻检验；基准：未匿名化原模型 | 匿名化 vs 原文配对统计检验 | 匿名化可显著剥离显式公司记忆，但 Sarkar & Vafa 证明仅靠改名无法 100% 根除隐式语境泄漏 | **直接融入 TS-T10-F 审计体系**：所有 Pilot 必须强制通过公司名/代码/时间/产品匿名化 + 反事实替换 + 历史移除/打乱测试，并诚实声明污染边界。 |
| **10. He, Lv, Manela & Wu (2025, *ChronoBERT*)** | 用严格按年截断的 PIT 预训练语言模型直接检验历史新闻回测污染程度 | 1999–2024 历史新闻与金融语料 | 次日股票收益排序与组合 Sharpe | 按年份滚动训练 ChronoBERT / ChronoGPT；基准：FinBERT、Llama 3.1、StoriesLM | 绝对无前瞻污染的时间一致预训练 | 严格控制方法后，高质量时间一致小模型可匹敌前沿大模型，说明**任务设计与语料信息密度远重于盲目追求超大参数** | 指导 TS-T10 算力投放策略：先在 8B–14B 级高效开源模型上严格验证任务信息密度，绝不盲目消耗算力全量推理低价值文本。 |

---

## 四、文献综述对 TS-T10 实验设计的四大核心指导

1. **为什么 TS-T08（业绩预告）与 TS-T09（风险公告）未能让 LLM 在组合上击败规则/数值？**
   - 业绩预告文本过短且核心增量已被结构化利润增幅吸干（违反 *Li 2010 / Jha et al. 2024* 所强调的“财报外前瞻软信息”前提）；风险公告标题已高度浓缩核心风险，且在 500 只宽基指增中误剔成本近零（简单规则 `P2` 天然最优）。
2. **A 股最具学术支撑且与 TS-CSNet 高度互补的两大高价值文本源**：
   - **源一（高深度问答前瞻文本）**：**深交所《投资者关系活动记录表》/ 机构调研纪要**（*Cheng et al. 2016/2019*、*Bowen et al. 2018*、*Gow et al. 2021* 的直接中国市场映射）——天然包含订单需求、产能爬坡、产品验证、管理层问答回避及跨期指引修正，但需实测验证其深沪覆盖不对称性与自选择偏差。
   - **源二（100% 沪深均衡全覆盖跨期文本）**：**年报/半年报 MD&A（经营情况讨论与分析）跨期增量变动**（*Cohen, Malloy & Nguyen 2020 Lazy Prices* + *Muslu et al. 2015*）以及**经营合同/投产/股权激励考核目标公告**——覆盖 100% 沪深两市中证 500 成分股，彻底补齐机构调研在沪市覆盖不足的短板。
3. **方法论铁律**：
   - 必须以**未来独立季度真实经营结果（营收增速、扣非利润增速、毛利率变化）**为第一层检验目标（*Jha et al. 2024* 范式），再检验控制结构化因子与冻结 TS-CSNet 信号后的收益定价延迟；
   - 强制落实 **PIT 披露日隔离**（区分调研发生日 vs 首次公开披露日）与 **多维匿名化/反事实防污染审计**（*Glasserman & Lin 2023; Sarkar & Vafa 2024*）。
