# TS-CSNet V3.0 文献综述:文本资产定价、LLM 与前视偏差(核验版)

日期:2026-12-24。适用场景:中证500、双周调仓、指数增强。

## 0. 核验范围与限制(必读)

- 共收录 24 条(见 `literature_index.csv`)。VERIFIED 10 条,PARTIAL 10 条,UNVERIFIED 4 条。
- VERIFIED 的含义:我实际打开了 arXiv/NBER 页面并读到摘要或正文。多数只读到摘要。
- **未达成"深读 8-12 篇"的目标**。真正读到正文的只有 3 篇:2504.14765(仅引言开头)、2512.23847(摘要+引言)、2506.05019(几乎全文)。Lazy Prices 等只读到摘要。其余未打开的内容未记录,未编造。
- 被工具限制挡住的页面:SSRN(403)、Elsevier 页面(无法解析)、cfrn PDF(两次 TLS 握手失败)、Semantic Scholar(429)、Crossref 部分查询(429)。
- 未检索的种子项:Look-ahead-bench、业绩预告(业绩预披露)研究、互动易/e互动研究、中文新闻情绪与收益、分析师预期研究、Engelberg et al. 2025 与 Wu et al. 2025(仅在 2512.23847 的引言中被引用,标题未核实)。这些方向没有任何一条已核实文献,不能据此下结论。

## 1. 研究全景

1. **文本披露→收益**:Lazy Prices(Cohen-Malloy-Nguyen,JF 2020)是代表。摘要:1995-2014 美国 10-K/10-Q 全样本,做空"披露大幅变化者"、做多"不变者",月 alpha 最高 188bp;变化无公告日效应,收益在后续新闻/盈利披露时才出现,作者解读为投资者不注意。PEAD(Ball-Brown 1968、Bernard-Thomas 1989)与 Tetlock 2007 是经典背景,本次未核验。
2. **文本表示**:词典(Loughran-McDonald 2011,JF)→ 预训练模型(FinBERT,Araci 2019)→ 嵌入/LLM(Chen-Kelly-Xiu《Expected Returns and Large Language Models》,SSRN 4416687,仅核验到元数据)。Asset Embeddings(NBER w33651)主张持仓比文本更完备,是对"文本是否必要"的反向论证。
3. **生成式 LLM**:Lopez-Lira & Tang(arXiv 2304.07619)用知识截止后的新闻标题;Jha 等(NBER w32161)用电话会议构造投资分数,预测未来 9 季资本支出,高分公司未来异常收益为负;NBER w35949 做宏观预期。
4. **前视偏差/记忆**:这是目前对 TS-CSNet 风险最大的一支。
   - Glasserman & Lin(2309.17322):匿名化后样本内表现反而更好(distraction 效应大于 look-ahead),样本外无前视问题。
   - Lopez-Lira, Tang, Zhu(2504.14765):形式化为"不可识别";提示词约束无效,掩码无效(LLM 能从极少上下文重建实体与日期),嵌入同样记忆,截止后无回忆。
   - Jiang, Yan, Gao(2512.23847):提出 LAP 统计量并给出污染检验。
   - He 等(2502.21206):ChronoBERT/ChronoGPT,按时点训练;次日收益 Sharpe 与大 Llama 相当,作者称前视偏差"有限"。
   - Sarkar & Vafa(SSRN 4754678)、Pu & Chen(SSRN 7728739):仅元数据。
5. **多模态/时序基础模型**:FinMultiTime(2506.05019)、Kronos(2508.02739)。
6. **A 股**:cfrn 报告未能打开;Wang & Liu(IREF 2026,MD&A 相似度与崩盘风险,嵌入模型)仅核验元数据。**A 股文本→收益的证据在本次核验中基本空白**,这本身就是项目结论的重要限制。

## 2. 核心论文精读卡片

> 仅列已读到实质内容的论文。"读到的范围"栏如实标注。

### 卡片 A:The Memorization Problem(2504.14765)
- 标题/作者:The Memorization Problem: Can We Trust LLMs' Economic Forecasts?;Alejandro Lopez-Lira, Yuehua Tang, Mingyin Zhu(佛罗里达大学)
- 年份/状态:2025 首版,页面注明本版为 2026-08-24;预印本(arXiv)
- URL:https://arxiv.org/html/2504.14765v2(已打开)
- 读到的范围:摘要 + 引言前半。
- 内容:把"预测能力在训练窗内不可识别"形式化为定理;指出提示约束、遗忘微调、小模型替代等常见方案都无法解决(引言原文只列出前两项并预告第三项,其余未读)。实证:LLM 能精确回忆截止前宏观/金融数值,掩码失败,嵌入也记忆,截止后无回忆。
- 数据/样本/OOS/成本/代码:未读。
- 弱点:结论偏强;证据主要来自数值回忆而非个股新闻预测,迁移到"文本→选股"需要自行验证。
- 与 TS-CSNet 适配度:高(方法论层面)。可借鉴:训练窗内的 LLM 信号一律视为被污染,正式评估只用截止后样本。不建议迁移:无。

### 卡片 B:Detecting Lookahead Bias in LLM Forecasts(2512.23847)
- 作者:Wenxi Jiang, Yutong Yan, Zhenyu Gao(香港中文大学,据页面脚注);2026-06 v2;预印本
- URL:https://arxiv.org/html/2512.23847v2(已打开)
- 读到的范围:摘要 + 引言前半。
- 内容:对"公司-日期"对发起仅含日期的回忆查询,估计 Lookahead Propensity(LAP)。LAP 在样本内明显为正,截止后塌缩至约零。检验:准确性回归中 LAP×LLM预测 的交互项为正即污染。两个应用(新闻标题→收益;电话会议→资本支出)均显示高 LAP 样本预测力更强,截止后交互不显著。文末提到检测流程以 CLAUDE.md 指令文件发布。
- 未读:样本期、模型清单、系数。
- 与 TS-CSNet 适配度:高。可借鉴:对每个候选 LLM 对中证500成分股-日期做 LAP 检验,作为上线门槛。不建议迁移:直接照搬其结论,须在中文文本+国产模型上重做。

### 卡片 C:FinMultiTime(2506.05019)
- 作者:Wenyan Xu 等(提交者;作者列表仅部分可见);2025-06 v1,2025-09 v2;"Under review"
- URL:https://arxiv.org/html/2506.05019v2(已打开,读到近乎全文)
- 数据:S&P 500 与沪深300 的新闻、结构化财报表、K线图、价格序列,2009-2025,分钟/日/季频,112.6GB,HuggingFace 发布。
- 实验设置:仅取 70 只股票(各 35 只指数中"最有影响力"的成分股);77,702 条情绪标注新闻;输入 96 天预测后 24 天;对比 RNN/LSTM/GRU/1D-CNN/TimeNet 及 CALF、ChatTime、FTS-Text-MoE。
- 结果(原文数字):HS300 的 24h 水平,GRU 的 MSE 由 0.2523(纯价格)降到 0.0727(加图像趋势);S&P500 的 48h,CNN 由 0.0151 降到 0.0053(加新闻情绪)。HS300 35 只:FTS-Text-MoE MAE 0.3817/MSE 0.5010,优于 ChatTime(0.5643/0.5117)与 CALF(0.5301/0.5718)。
- 弱点(逐条):
  - 指标是 MSE/MAE 的价格水平预测,没有 RankIC、分组收益、成本。
  - 70 只大盘股,代表性不足;"最有影响力"挑选方式本身带来选择偏差。
  - 未见训练/测试切分的说明(如是否按时间切分),未读到时间对齐/新闻时间戳处理细节。
  - 摘要说 5,105 只,HTML v2 说 5,586 只;摘要称"moderate gains",结论称"significantly/substantially",表述不一致。
  - 附录自述"完整流程与代码将发布"(尚未发布的措辞),复现性待验证。
  - 情绪标注使用摘要+情绪模型,附录承认摘要重复、分数不稳定。
- 与 TS-CSNet 适配度:中。可借鉴:沪深300 新闻+财报+K线的对齐数据可作文本/多模态消融的起点。不建议迁移:其 MSE 改善幅度不能当作选股增益的证据。

### 卡片 D:Chronologically Consistent LLMs(2502.21206)
- 作者:Songrun He 等(提交者)。预印本 v3 2025-07。URL:https://arxiv.org/abs/2502.21206
- 读到的范围:仅摘要。
- 内容:ChronoBERT/ChronoGPT 只用各时点可得文本训练;NLP 基准与 BERT 相当或更好;次日收益新闻预测的 Sharpe 与大 Llama 相当,作者据此认为前视偏差"有限"。
- 弱点/未读:样本期、成本、中文适用性均未读。"偏差有限"是作者对该应用的结论,不能外推。
- 适配度:中高。可借鉴:思路——用时点一致的小模型做对照基线。不建议迁移:直接使用英文模型。A 股需自训或确认有无中文版(本次未查到)。

### 卡片 E:Can ChatGPT Forecast Stock Price Movements?(2304.07619)
- 作者:Alejandro Lopez-Lira, Yuehua Tang(作者名取自 2512.23847 引用,abs 页未列出)。arXiv v6 2025-10。URL:https://arxiv.org/abs/2304.07619
- 读到的范围:仅摘要。摘要:使用知识截止后标题;GPT-4 对"不可交易的初始反应"组合日命中率约 90%;分数对后续漂移有显著预测力,小盘与负面新闻更强;随 LLM 采用,策略收益下降。
- 弱点:漂移集中在小盘与负面新闻,与中证500 中盘不一致;"不可交易的初始反应"说明命中率不等于可交易 alpha;成本未读。
- 适配度:中。可借鉴:截止后样本检验;采用度衰减的思路(因子拥挤)。

### 卡片 F:Lazy Prices(NBER w25084 / JF 2020)
- 作者:Lauren Cohen, Christopher Malloy, Quoc Nguyen。JF 75(3):1371-1415(NBER 页面核实)。URL:https://www.nber.org/papers/w25084
- 读到的范围:摘要。
- 内容:见 §1。弱点:美国披露体制;月度 alpha 未在本次核验中看到因子控制与成本细节。
- 适配度:中。双周频率下,年报/半年报文本变化的信号时间过长,更适合作为慢变量过滤或风险控制,而不是主信号。

### 卡片 G:Kronos(2508.02739)
- URL:https://arxiv.org/abs/2508.02739;预印本;提交者 Yu Shi,作者列表未取。
- 读到的范围:摘要。内容:12B 条 K线、45 交易所预训练;零样本 RankIC 比最强 TSFM 高 93%,比最佳非预训练基线高 87%;波动率 MAE 低 9%;模型公开。
- 弱点:百分比提升缺少绝对 RankIC;预训练语料是否涵盖测试期未核实(与 LLM 记忆同类风险);成本与换手未读。
- 适配度:中。可作 TS-CSNet 的价格侧强基线/编码器候选。

### 卡片 H:Asset Embeddings(NBER w33651)
- URL:https://www.nber.org/papers/w33651。读到:摘要(2025-04)。
- 内容:持仓包含全部相关定价信息;从持仓学习资产嵌入;在估值、收益共动、机构持仓决策三类基准上评估;并给出 LLM 对相似公司群做叙事的框架。
- 适配度:中。A 股可用基金季报重仓、融资融券或北向数据近似"持仓共现嵌入",与文本嵌入对比。不建议:直接迁移 13F 设定。

### 卡片 I:Glasserman & Lin(2309.17322)
- URL:https://arxiv.org/abs/2309.17322;预印本 2023-09。读到:摘要。
- 内容:匿名化后样本内表现更好(distraction 效应),样本外无前视问题。与 2504.14765 的"掩码无效"结论存在张力,不可当作匿名化足够的依据。

### 卡片 J:Jha 等 ChatGPT and Corporate Policies(NBER w32161)
- URL:https://www.nber.org/papers/w32161;读到:摘要。作者页面未显示。
- 内容:见 §1。弱点:电话会议在 A 股覆盖有限;需用 LAP 检验污染(2512.23847 已把"电话会议→资本支出"作为检验应用)。

(未单独成卡:FinBERT、LM 词典、Ke-Kelly-Xiu 等,仅有摘要或元数据。)

## 3. 方法比较矩阵

| 论文 | 文本来源 | 表示/模型 | 目标 | 前视偏差处理 | 已读证据层级 |
|---|---|---|---|---|---|
| Lazy Prices | 10-K/10-Q | 文本相似度 | 月度收益 | 无需(非 LLM) | 摘要 |
| LM 词典 | 10-K | 词典计数 | 情绪 | 无需 | 仅元数据 |
| FinBERT | 金融新闻/句子 | BERT | 情绪分类 | 未涉及 | 摘要 |
| Lopez-Lira & Tang | 新闻标题 | GPT-4 打分 | 次日收益/漂移 | 用截止后样本 | 摘要 |
| Jha 等 | 电话会议 | ChatGPT 打分 | 资本支出/收益 | 未知 | 摘要 |
| Glasserman & Lin | 新闻标题 | GPT 情绪 | 收益 | 匿名化 | 摘要 |
| Lopez-Lira 等 | 数值/文本回忆 | 多个 LLM | 记忆检验 | 论证无解,只能用截止后 | 引言 |
| Jiang 等 | 新闻/电话会议 | LAP 检验 | 污染检验 | LAP 交互项 | 摘要+引言 |
| ChronoBERT | 新闻 | 时点一致 BERT/GPT | 次日收益 | 时点训练 | 摘要 |
| FinMultiTime | 新闻+财报+K线 | 多种时序/文本融合 | 价格水平 MSE | 未读到 | 近全文 |
| Kronos | K线 | 自回归 TSFM | RankIC/波动率 | 未读到 | 摘要 |
| Asset Embeddings | 持仓/文本 | Word2Vec/BERT/推荐 | 估值/共动 | 不适用 | 摘要 |

## 4. 批判性分析

1. **记忆是第一风险**。若 TS-CSNet 用现成 LLM 对 2015-2025 年的中文新闻/公告打分再回测,2504.14765 的论证表明结果无法区分技能与记忆;2512.23847 的 LAP 检验是目前可操作的诊断。匿名化(Glasserman-Lin)有价值,但与"掩码无效"的结论冲突,不应单独依赖。
2. **ChronoBERT 的"偏差有限"只对其应用成立**:英文新闻、次日收益、与 Llama 比较。不能推到中文、双周频、选股组合。
3. **评估指标陷阱**:FinMultiTime 用价格水平 MSE/MAE,改善幅度极大(如 0.2523→0.0727),但这类指标在价格有强自相关时容易被"跟随上一期"刷高;没有 RankIC、成本、因子控制。不能作为选股增益证据。
4. **小样本与挑选**:FinMultiTime 实验只用 70 只"最有影响力"的股票。
5. **漂移集中在小盘与负面新闻**(Lopez-Lira & Tang 摘要),与中证500 流动性和 A 股融券约束不匹配;多头侧负面新闻无法交易。
6. **采用度衰减**:同一论文称策略收益随 LLM 采用下降,意味着公开 LLM 信号的衰减风险。
7. **A 股证据缺口**:本次未能核实任何 A 股文本→收益文献的细节(cfrn 无法打开,IREF 论文只核验元数据)。

## 5. 对 TS-CSNet 的具体启发

以下为基于已读证据的建议,标注"(推断)"的是我的设计判断,不是文献结论。

1. **文本来源**(推断):优先选发布时间戳可审计的来源——交易所公告(含业绩预告)、定期报告;其次是新闻。互动易/e互动文本未检索到文献,在没有证据前只作探索性特征。
2. **信号期限**(推断):Lazy Prices 的信号来自年报/季报文本变化,更新慢;双周调仓下作慢变量或过滤器。新闻/公告情绪衰减快,用 1-10 个交易日窗口检验,并强制 T+1 开盘/可交易时点对齐(FinMultiTime 未披露此细节,不可照搬其对齐)。
3. **前视偏差**:
   - 评估划分:LLM 截止日后的样本作为唯一"干净"测试集(2504.14765 的核心结论)。
   - 对每个候选模型跑 LAP 检验(2512.23847),LAP×信号交互显著则降级或弃用。
   - 用时点一致的模型作对照(ChronoBERT 思路);中文版需自训或确认(本次未查到)。
   - 匿名化只作为辅助,不能作为通过检验的依据。
4. **必须的基线**:纯价量因子(含 Kronos 零样本编码作强价格基线);传统文本基线(词典/TF-IDF/相似度变化,如 Lazy Prices 式);FinBERT 类中小编码器;Barra 风格因子正交化后的增量 RankIC;含成本的双周换手。
5. **多模态**:先在中证500全体上做"价格 only vs 价格+文本"消融,以 RankIC/多空与超额收益(扣费)报告,不用 MSE。
6. **持仓嵌入**(推断):Asset Embeddings 的思路可用基金重仓/北向持仓近似,作为文本之外的第二表示;未验证 A 股数据可得性。

## 6. 种子项元数据差异

- "ChatGPT and Corporate Policies NBER w32161":标题与编号核实一致,但 NBER 页面未显示作者,作者名未核实。
- "Generative AI Managerial Expectations NBER w35949":实际标题为 "Generative AI, Managerial Expectations, and Economic Activity"。作者与日期页面未显示。
- "Sarkar & Vafa 'Lookahead bias in pretrained LMs'":Crossref 记录标题为 "Lookahead Bias in Pretrained Language Models"(SSRN 4754678)。
- "arXiv 2309.17322":实际标题 "Assessing Look-Ahead Bias in Stock Return Predictions Generated By GPT Sentiment Analysis";作者以引用 "Glasserman and Lin, 2023" 间接确认,abs 页只显示提交者 Caden Lin。
- "arXiv 2504.14765":HTML 页面标题为 "The Memorization Problem: Can We Trust LLMs' Economic Forecasts?",作者为 Lopez-Lira, Tang, Zhu。
- "ChronoBERT/ChronoGPT He et al":实际标题 "Chronologically Consistent Large Language Models"。
- "FinMultiTime arXiv 2506.05019":标题与种子一致;HS300 股票数/总股票数在摘要与 HTML 之间不一致(5,105 vs 5,586)。
- "MD&A similarity and crash risk doi 10.1016/j.iref.2026.105553":实际标题 "MD&A disclosure similarity and stock price crash risk: Evidence from embedding model";作者 Guangyao Wang, Weiqi Liu;IREF vol 110(2026-09)。
- 无法打开:cfrn PDF(UNVERIFIED)、Chen-Kelly-Xiu(仅元数据,SSRN 4416687,Crossref 年份标为 2026)、Look-ahead-bench(未检索)、业绩预告/互动易/中文新闻情绪/分析师预期(未检索)。
