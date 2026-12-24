# TS-T06-B：前沿文献与技术路线研究

> 检索日期：2026-12-23 至 12-24  
> 文献索引：`outputs/v3_research/t06/literature/literature_index.csv`  
> 开源与模型调查：见《算力与模型选型报告》及 `outputs/v3_research/t06/literature/model_candidates.csv`

## 0. 核验范围（先读这一节）

| 项目 | 数量 |
|---|---:|
| 收录文献 | 30 |
| 实际读到正文（引言及以后的章节） | 5：FinMultiTime、Memorization Problem、Detecting Lookahead Bias、SER（结构化事件表征）、LM 选股审计（CSI 500） |
| 索引核验状态 | VERIFIED 13、PARTIAL 14（摘要或元数据）、UNVERIFIED 3 |
| 未能打开 | cfrn 全文 PDF、SSRN 各页面、Elsevier 正文 |

阻塞原因：SSRN 返回 403；Elsevier 正文需订阅；cfrn、上交所、深交所等部分国内 HTTPS 站点在当前网络下 TLS 握手被中断（与 VPN 有关，详见《文本数据可行性报告》）。

**没有读到的细节一律不写。** 下文凡是“结果”“样本”只来自已打开的页面；我的推断单独标为“（推断）”。

“8–12 篇精读”只完成了 5 篇的正文阅读，另有 3 篇（Chen-Kelly-Xiu、ChronoBERT、Lazy Prices）读到摘要后做了卡片，其余靠摘要。这是本阶段文献部分的真实缺口，列为 TS-T07 的补课任务（需要用户用学校网络下载 SSRN/Elsevier 全文，清单见第 6 节）。

## 1. 研究全景

| 方向 | 代表研究 | 已有共识 | 对 TS-CSNet 的含义 |
|---|---|---|---|
| 文本资产定价 | Lazy Prices（Cohen-Malloy-Nguyen, JF 2020）；Loughran-McDonald（JF 2011）；Tetlock（JF 2007）；Ke-Kelly-Xiu（NBER WP） | 披露文本的“变化”和“语气”含有慢速扩散的信息；市场注意力有限 | 定期报告信号更新慢，适合作慢变量或风险过滤 |
| 盈利公告与漂移 | Ball-Brown（1968）、Bernard-Thomas（1989）；A 股：Truong（JIFMIM 2011，1994–2009 存在 PEAD）；Chen-Kelly-Xiu（arXiv 2612.17923）在美国盈利公告上发现文本意外能预测数值意外之外的漂移 | 盈利信息的漂移是最稳健的文本相关异象之一 | **业绩预告**是 A 股最接近的对象，H1 的核心依据 |
| 文本表征 | FinBERT（Araci 2019；Huang-Wang-Yang CAR 2023）；LLM embedding（Chen-Kelly-Xiu） | 预训练表征优于词典，但增量常集中于短期 | 先比较“简单方法 vs embedding”，不能默认 LLM 更好 |
| 生成式 LLM | Lopez-Lira & Tang（arXiv 2304.07619）；Jha 等（NBER w32161）；NBER w35949 | LLM 打分有预测力，但多在次日、小盘、负面新闻；随采用度上升而衰减 | 双周中盘多头场景的可迁移性有限 |
| 未来信息污染 | Glasserman-Lin（2309.17322）；Lopez-Lira-Tang-Zhu（2504.14765）；Jiang-Yan-Gao（2512.23847）；He 等 ChronoBERT（2502.21206）；Sarkar-Vafa（SSRN 4754678） | 训练窗内的 LLM 预测在统计上不可识别；匿名化与提示约束不能根除；时点一致模型与截止后样本是主要出路 | **强制约束**：LLM 结论只在模型截止日之后的样本上成立 |
| 多模态 | FinMultiTime（2506.05019）；Kronos（2508.02739）；SER（2512.19484） | 多数工作用价格水平 MSE 或小股票池评测，缺少成本与因子控制 | 多模态端到端暂无可靠投资证据 |
| A 股文本 | Zhou-Fan-Xue（Management Science 2024，FarmPredict）；Tan-Wu-Zhang（SSRN 4712248 / cfrn）；Sak-Lai-Ronchetti（SSRN 7604180）；Wang-Liu（IREF 2026） | 结果分歧大：有报告多空年化 35–90% 的，也有用 CSMAR 新闻找不到稳健可预测性的 | A 股新闻证据不稳，公告类信息更可审计 |

## 2. 核心论文精读卡片

### 卡片 1：The Memorization Problem（arXiv 2504.14765）

* 作者：Alejandro Lopez-Lira, Yuehua Tang, Mingyin Zhu。预印本，v2（页面写本版 2026-08）。
* 读到：摘要与引言前半。
* 研究问题：LLM 的经济预测能力能否与“记住了答案”区分？
* 主要内容：作者把训练窗内预测能力的不可识别性写成定理；实证显示 LLM 能精确回忆截止前的宏观与金融数值；遮掩实体名称后仍能从上下文重建实体与日期；embedding 同样带有记忆；截止后回忆消失。
* 缺陷：证据主要是数值回忆，不是个股文本选股；迁移到 A 股公告需自行验证。
* 对 TS-CSNet：**直接采用其评估原则**——LLM 信号的正式检验只用模型截止日之后的样本。

### 卡片 2：Detecting Lookahead Bias in LLM Forecasts（arXiv 2512.23847）

* 作者：Wenxi Jiang, Yutong Yan, Zhenyu Gao。预印本 v2（2026-06）。
* 读到：摘要与引言前半。
* 方法：对“公司–日期”只给日期发起回忆查询，估计 Lookahead Propensity（LAP）；在预测准确性回归中检验 LAP × LLM 预测的交互项。样本内 LAP 为正，截止后接近 0。
* 对 TS-CSNet：可直接改造为中文版本，作为每个候选 LLM 的上线门槛（D5 设计采用）。

### 卡片 3：Structured Event Representation and Stock Return Predictability（arXiv 2512.19484）

* 作者：Gang Li（CUHK）, Dandan Qiao, Mingxuan Zheng（NUS）。预印本，2025-12-22。读到正文。
* 数据：美国主要报纸新闻（含 Factiva），CRSP 收益；2008–2022 年测试；滚动 5 年训练、1 年测试，共 15 年样本外。
* 方法：用 gpt-3.5-turbo-0125 把新闻抽成“主体–动作–客体”事件三元组，结合知识图谱与抽取后校验，再用注意力模型与公司表征交互预测截面收益。
* 结果（原文）：日频多空年化 10.93%、Sharpe 0.78；周频 5.23%、Sharpe 0.63；RavenPack 与 LM 词典基线不显著。
* 缺陷：gpt-3.5 的训练截止在测试期之内，前视偏差没有被正面排除；没有看到成本扣除；样本以美国大盘股为主。
* 对 TS-CSNet：**“结构化抽取优于直接 embedding”这一思路值得借鉴**，与 H1、H2 的“LLM 只做有证据的结构化抽取”一致。不迁移其大模型 API 依赖。

### 卡片 4：From Language-Model Stock Rankings to Testable Economic Rules（arXiv 2610.01213）

* 作者：Shuai Wu 等。预印本 v2（2026-11-07）。读到正文前部与方法。
* 数据：SSE 50、CSI 300、**CSI 500**；开发期信号 2014-12 至 2019-11，测试期 2019-12 至 2025-11，72 个月度持有期；9 个特征分位数输入；公司名、日期、代码匿名化。
* 结果（原文摘要）：LLM 排序与简单线性规则的 Spearman 一致度 0.92–0.98（SSE 50）；10bp 单边成本下，模型减规则的收益差在多重检验调整后**没有显著结果**。
* 意义：这是本次找到的唯一同时覆盖 CSI 500、成本、多重检验、匿名化的研究。它的负面结论说明：让 LLM 读“数字特征”给股票打分，大体等于一个线性因子规则，没有额外价值。
* 对 TS-CSNet：**否决“LLM 直接读因子打分”路线**。LLM 只应用在数字之外的信息（文本原因、事件）。

### 卡片 5：FinMultiTime（arXiv 2506.05019）

* 预印本（v2 2025-09，在审）。读到近全文（由文献子任务完成）。
* 数据：S&P 500 与沪深 300 的新闻、财报表、K 线图、价格，2009–2025，约 112.6 GB，Hugging Face 公开。
* 实验：只用 70 只最有影响力的股票；目标是价格水平的 MSE/MAE。
* 缺陷：价格水平 MSE 不能反映截面排序与可交易收益；股票池极小且经过挑选；摘要与正文的股票数不一致（5,105 vs 5,586）。
* 对 TS-CSNet：可作沪深 300 文本的补充数据源；**其指标改善不能作为选股价值的证据**。

### 卡片 6：Lazy Prices（NBER w25084；Journal of Finance 75(3), 2020）

* 读到：NBER 摘要页。
* 内容：美国 10-K/10-Q，1995–2014；披露文本大幅变化的公司未来收益更差；收益不在披露日出现，而在之后的新闻与盈利公告中逐步兑现。
* 对 TS-CSNet：年报 MD&A 相似度属于慢变量。双周调仓下更适合作为尾部风险过滤（与 Wang-Liu IREF 2026 的“MD&A 相似度与崩盘风险”方向一致，后者仅核到元数据）。

### 卡片 7：Expected Returns and Large Language Models（Chen, Kelly, Xiu；arXiv 2612.17923，SSRN 4416687）

* 读到：arXiv 摘要页（v1，2026-12-11）。
* 内容：两种新闻表征——现成 embedding 与“可解释正则化 embedding”（用条件回答概率测量预设经济属性）；现金流新闻与预期修正最能预测次日收益；在盈利公告中，文本意外能预测数值意外与公告初始反应之外的漂移；预测力在模型知识截止后仍存在。
* 对 TS-CSNet：给 H1 提供最直接的机制依据——**盈利公告的文本部分在数字之外还有信息**。需注意：这是美国次日收益为主的结论，双周频率要单独验证。

### 卡片 8：Chronologically Consistent LLMs（arXiv 2502.21206）

* 读到：摘要。按时点训练的 ChronoBERT/ChronoGPT，次日收益预测的 Sharpe 与大型 Llama 接近，作者认为前视偏差在其应用中有限。
* 对 TS-CSNet：中文没有现成的时点一致模型。**（推断）** 可用“不同发布年代的开源模型对比”近似（D5 设计）。

### 只读到摘要或元数据的研究（简表）

| 研究 | 状态 | 关键信息（已读部分） | 主要疑点 |
|---|---|---|---|
| Lopez-Lira & Tang, Can ChatGPT Forecast Stock Price Movements?（2304.07619） | 预印本 v6 | 截止后新闻标题；漂移集中在小盘与负面新闻；随采用度上升而衰减 | 中盘多头难以利用负面新闻 |
| Glasserman & Lin（2309.17322） | 预印本 | 匿名化后样本内表现反而变好（分心效应）；样本外无前视问题 | 与 2504.14765 的“遮掩无效”结论冲突 |
| Jha 等, ChatGPT and Corporate Policies（NBER w32161） | 工作论文 | 电话会议 → 未来资本支出 | A 股电话会议覆盖少 |
| Generative AI, Managerial Expectations, and Economic Activity（NBER w35949） | 工作论文 | 宏观层面的管理层预期 | 题目与用户给出的略有不同（含 “and Economic Activity”） |
| Asset Embeddings（NBER w33651） | 工作论文 | 从持仓学习资产表征 | A 股持仓数据季度低频 |
| Kronos（2508.02739） | 预印本 | K 线基础模型，零样本 RankIC 相对提升 87–93% | 只有相对值；预训练语料可能覆盖测试期 |
| Zhou, Fan, Xue, How Much Can Machines Learn Finance from Chinese Text Data?（Management Science 70(12), 2024） | 已发表 | 因子增强稀疏回归（FarmPredict）从中文新闻学习收益 | 正文未读 |
| Tan, Wu, Zhang, Large Language Models and Return Prediction in China（SSRN 4712248；cfrn 版本） | 工作论文 | 中文新闻；BERT、RoBERTa、FinBERT、百川、ChatGLM、InternLM 与集成；多空年化 35–90%（不同版本摘要数字不同） | 收益量级远超可交易水平；成本、容量、截止期处理未读 |
| Sak, Lai, Ronchetti, Interpreting News for Unsophisticated Investors in the Chinese A-Share Market（SSRN 7604180） | 工作论文 | 用 CSMAR 新闻复现新闻冲击方法，四个设定中只有一个在 10% 水平边缘显著 | 与 Tan 等的结论直接矛盾 |
| Chen, Wei, Can LLMs Predict the A-Share Market?（SSRN 5565698） | 工作论文 | ChatGPT 情绪优于 DeepSeek（方向准确率与样本外 R²） | 以方向准确率为主 |
| Yu 等, Comparing ChatGPT and Three Chinese LLMs（SSRN 5177226） | 工作论文 | 新闻标题预测 A 股收益的模型比较 | 未读 |
| Wang, Liu, MD&A disclosure similarity and stock price crash risk（IREF 2026, doi 10.1016/j.iref.2026.105553） | 已发表 | embedding 计算 MD&A 相似度与崩盘风险 | 只核到元数据 |
| Truong, Post-earnings announcement abnormal return in the Chinese equity market（JIFMIM 21(5), 2011） | 已发表 | 1994–2009 A 股存在 PEAD | 早期样本 |
| Loughran & McDonald（JF 2011）；Tetlock（JF 2007）；FinBERT（Araci 2019） | 已发表/预印本 | 经典基线 | — |
| Sarkar & Vafa, Lookahead Bias in Pretrained Language Models（SSRN 4754678） | 工作论文 | 前视偏差 | 只核到元数据 |

## 3. 方法比较矩阵

| 研究 | 市场 | 文本 | 可得时间处理 | 预测目标 | 强基线/因子控制 | 成本 | 样本外 | 前视/记忆处理 | 适配度 |
|---|---|---|---|---|---|---|---|---|---|
| SER（2512.19484） | 美国 | 新闻 | 未详述 | 日/周截面收益 | LM 词典、RavenPack、FF5 alpha | 未见 | 滚动 15 年 | 未处理（gpt-3.5） | 中高（思路） |
| LM 排序审计（2610.01213） | **SSE50/CSI300/CSI500** | 无（数字特征） | 冻结规则 | 月度组合收益 | 5 个数值对照、线性规则 | **10bp** | 2019-12 至 2025-11 | 匿名化 | **高（负面证据）** |
| Chen-Kelly-Xiu（2612.17923） | 美国 | 新闻、盈利公告 | — | 次日收益、公告后漂移 | 数值意外、初始反应 | — | — | 截止后检验 | 高（H1 机制） |
| Lopez-Lira & Tang | 美国 | 新闻标题 | 截止后样本 | 次日收益 | — | — | 截止后 | 截止后样本 | 中 |
| Tan-Wu-Zhang | 中国 | 新闻 | — | 收益 | — | — | — | — | 中（未读） |
| Sak-Lai-Ronchetti | 中国 | CSMAR 新闻 | — | 收益 | — | — | — | — | 中（反证） |
| FinMultiTime | 美/中 | 新闻+财报+图 | 未披露 | 价格水平 MSE | 弱 | 无 | 不清楚 | 未处理 | 低 |
| Kronos | 多市场 | 无 | — | RankIC、波动 | TSFM 基线 | — | — | 未知 | 中（价格侧基线） |
| Lazy Prices | 美国 | 10-K/10-Q | 公告日 | 月度收益 | 因子 alpha | — | 全样本 | 不适用 | 中（慢变量） |

## 4. 批判性分析

1. **多数正面结果停在“次日”和“小盘”。** 与中证 500 双周调仓的距离很大。需要用事件研究直接测“首次可交易后第 10 个交易日以后还剩多少”。
2. **A 股新闻证据相互矛盾。** 同为 A 股新闻，有的报告多空年化 35% 以上，有的找不到稳健可预测性。量级巨大的结果往往对应等权、小盘、未扣成本的多空组合。
3. **LLM 读数字没有增量。** 唯一覆盖 CSI 500 并扣成本的研究（2610.01213）结论为否。
4. **记忆问题对回测是致命的。** 用 2024–2025 年发布的模型给 2013–2025 年的公告打分，模型可能已经读过事后新闻。2504.14765 证明这在训练窗内无法识别；只有截止后的样本是干净的。对 TS-CSNet 而言，这意味着 LLM 部分的“真样本外”只有模型截止日到今天这段很短的时间，而 2023–2026 年又已被 V2 研究反复观察。
5. **结构化抽取比整段 embedding 更容易审计。** SER 与 Chen-Kelly-Xiu 的可解释表征都指向这个方向。
6. **常见缺陷核对**：价格水平 MSE 代替投资收益（FinMultiTime）；股票池极小（FinMultiTime 70 只）；未扣成本（SER、FinMultiTime）；忽视记忆（SER）；没有强量价基线（多数 A 股 LLM 论文）。

## 5. 对 TS-CSNet 的具体启发

| 编号 | 启发 | 来源 |
|---|---|---|
| L1 | 首选文本：**业绩预告与业绩预告修正**，其次是重大经营与风险公告；新闻放后 | Chen-Kelly-Xiu 公告漂移；A 股 PEAD；公告时间可审计 |
| L2 | 先测“结构化数值”，再测“文本语义”，最后才测“LLM” | 2610.01213 的负面证据；任务书 D2 三层问题 |
| L3 | LLM 只做“有原文证据的结构化抽取”，不让它给股票打分 | SER；2610.01213 |
| L4 | 正式检验只用模型截止日之后的样本；对每个模型做中文 LAP 检验 | 2504.14765；2512.23847 |
| L5 | 信号衰减必须在 1/2/5/10/20/60 日上测，并只看首次可交易之后 | 多数正面结果集中于次日 |
| L6 | 强基线：TS-CSNet V2 冻结信号、业绩预告数值规则、词典/TF-IDF | 各文献缺强基线的教训 |
| L7 | 多模态端到端暂缓，等文本信号在因子层面先证明增量 | FinMultiTime、Kronos 只有弱证据 |

## 6. 需要用户协助获取的全文

以下全文在当前网络下打不开。若学校图书馆可下载，请放到 `D:\QuantProjects\tscs-alpha\docs\v3\papers\`（该目录不会提交 Git）：

1. Tan, Wu, Zhang, Large Language Models and Return Prediction in China（SSRN 4712248）
2. Zhou, Fan, Xue, Management Science 2024, doi 10.1287/mnsc.2022.01468
3. Wang, Liu, IREF 2026, doi 10.1016/j.iref.2026.105553
4. Sak, Lai, Ronchetti（SSRN 7604180）
5. Sarkar, Vafa（SSRN 4754678）
6. 任意 1–2 篇 A 股业绩预告与股价反应的中文核心期刊论文（如《会计研究》《经济研究》中关于业绩预告市场反应的研究）

## 7. 种子文献元数据核对

| 种子 | 核对结果 |
|---|---|
| Lazy Prices NBER w25084 | 一致；正式发表于 Journal of Finance 75(3), 2020 |
| Jha et al. NBER w32161 | 标题一致；NBER 页面未显示作者，未单独核实作者 |
| NBER w35949 | 完整标题为 “Generative AI, Managerial Expectations, and Economic Activity” |
| Large Language Models and Return Prediction in China | 作者 Lin Tan, Huihang Wu, Xiaoyan Zhang（SSRN 4712248）；cfrn PDF 无法打开；两个版本摘要中的收益数字不同 |
| MD&A similarity and crash risk | 作者 Guangyao Wang, Weiqi Liu；IREF 2026 |
| arXiv 2309.17322 | 一致；作者 Glasserman 与 Lin 通过他文引用间接确认 |
| arXiv 2504.14765 | 一致；作者 Lopez-Lira, Tang, Zhu |
| FinMultiTime arXiv 2506.05019 | 一致；摘要与正文股票数不一致 |
| Asset Embeddings NBER w33651 | 一致 |
