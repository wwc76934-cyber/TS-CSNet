# 开源项目与模型调研(调研日期 2026-12-24)

说明:所有日期、stars、license 来自 2026-12-24 当天对 GitHub API / HuggingFace API / 模型卡的实际读取。未读到的写 UNVERIFIED。"估算"指按参数量×字节数推算,非官方数据。本次未读到任何一个模型卡声明训练数据截止时间,所有 cutoff 均为 UNVERIFIED。

## 1. 开源项目评估表

| 项目 | URL(已打开) | 最近更新 | stars | license | 可运行 | 数据公开 | PIT 适用性 | PyTorch | 复用成本 | 结论 |
|---|---|---|---|---|---|---|---|---|---|---|
| Qlib | https://github.com/microsoft/qlib | pushed 2026-12-09;最新 release v0.9.8 | 51,388 | MIT | 是 | 数据需自行准备(README 提 PIT 数据库功能,2022-03 发布) | 有 Point-in-Time DB 支持(README 所列) | 是 | 中。注意 README 警告:源码主干含"未发布的破坏性变更"(artifact 加载需 trusted=True),建议固定 PyPI 版本 | 推荐:回测/因子评估框架 |
| Kronos | https://github.com/shiyu-coder/Kronos | 最后 commit 2026-04-13 | 50,612 | MIT | 是(`pip install -r requirements.txt`,Python 3.10+) | 模型公开(HF NeoQuasar/Kronos-mini/small/base),训练数据未公开 | 仅价格 K 线,README 提供基于 Qlib 的 A 股微调示例;训练 cutoff UNVERIFIED | 是 | 低-中。上下文仅 512(small/base);只含 OHLCV,不含文本 | 可选扩展:价量基线/特征;非核心 |
| FinGPT | https://github.com/AI4Finance-Foundation/FinGPT | 最后 commit 2026-12-15 | 21,851 | MIT | 部分(以英文数据为主,README 未读完) | 部分 | 差(新闻情绪标签面向英文/美股,UNVERIFIED 中文 A 股覆盖) | 是 | 高(需重新适配中文) | 仅借鉴 LoRA 微调流程 |
| DISC-FinLLM | https://github.com/FudanDISC/DISC-FinLLM | pushed 2023-11-01 | 899 | Apache-2.0 | 基于旧底座 | 部分 | 差,模型老 | 是 | 高 | 不推荐 |
| XuanYuan (度小满) | https://github.com/Duxiaoman-DI/XuanYuan | pushed 2025-01-07 | 1,325 | 仓库无 license 标签;HF XuanYuan-6B 为 llama2 license | 是 | 否(模型权重) | 中,基座旧 | 是 | 中 | 备选,优先级低于 Qwen3.x |
| Fin-R1 | https://huggingface.co/SUFE-AIFLM-Lab/Fin-R1 | HF lastModified 2025-03-21 | likes/stars 未读;dl=1,130 | HF 无 license 标签 | 是(7.6B) | 模型公开 | 中,UNVERIFIED | 是 | 中 | 备选,仅元数据已读 |
| Mengzi (mengzi-bert-base-fin) | https://github.com/Langboat/Mengzi ; HF Langboat/mengzi-bert-base-fin | GitHub pushed 2022-11-29;HF 2023-05-08 | 542 | Apache-2.0 | 是 | 权重公开 | 好(2022 年权重,对 2023+ 文本无前视),但只是预训练 BERT | 是 | 低,但需自行微调 | 低成本 baseline |
| finbert-tone-chinese | https://huggingface.co/yiyanghkust/finbert-tone-chinese | HF 2024-02-06 | likes 68 / dl 25,512 | Apache-2.0 | 是(0.102B) | 权重公开 | 好(2024-02 发布) | 是 | 很低(3 分类情绪) | 推荐作为"简单文本情绪"基线 |
| Erlangshen (Fengshenbang-LM) | https://github.com/IDEA-CCNL/Fengshenbang-LM | pushed 2026-06-08 | 4,117 | Apache-2.0 | 是 | 权重公开 | 好(权重 2022-2023) | 是 | 低 | 备选基线(HF Erlangshen-Roberta-110M-Sentiment,2022-04) |
| BBT-Fin | GitHub 搜索未命中(ssbuild/bbt-fin 404) | - | - | - | UNVERIFIED | UNVERIFIED | UNVERIFIED | - | - | 未验证,不纳入 |
| FinMTEB | https://github.com/yixuantt/FinMTEB | pushed 2026-12-23 | 56 | Apache-2.0 | 是(基于 mteb) | 是;README 说明 64 个金融数据集(中英),63 个注册任务含 28 个中文 | 评测集,不涉及 PIT | 是 | 低 | 推荐:用 28 个中文任务选 embedding |
| DuEE-fin | https://huggingface.co/datasets/FinanceMTEB/DuEE-fin(镜像);原数据集为百度 DuEE | HF 2024-07-15 | dl 91 | 未标注(UNVERIFIED) | 是 | 是(10k-100k 行) | 无时间字段,仅可用于事件类型/抽取训练,不可用于回测 | 是 | 中 | 推荐:公告事件抽取的训练/评测集 |
| Duxiaoman-DI/FinCorpus | https://huggingface.co/datasets/Duxiaoman-DI/FinCorpus | 2023-09-22 | likes 83 | Apache-2.0 | 是 | 是(100k-1M 行 json,中文金融) | 差:数据截至 2023-09,无可靠发布时间戳,不适合当 PIT 样本;适合预训练/微调 | 是 | 低 | 仅用于领域微调,不用于回测 |
| FinMultiTime | HF 搜索与 GitHub 搜索均未命中 | - | - | - | UNVERIFIED | UNVERIFIED | UNVERIFIED | - | - | 未验证,不纳入 |
| Alphalens | https://github.com/stefan-jansen/alphalens-reloaded | pushed 2026-12-23 | 718 | Apache-2.0 | 是 | n/a | n/a | 否(pandas) | 低 | 推荐:因子 IC/分层评估 |
| Qlib 周边 RD-Agent | https://github.com/microsoft/RD-Agent | pushed 2026-12-10 | 15,908 | MIT | 是 | n/a | 依赖 LLM,存在污染风险 | 是 | 高 | 不纳入(超出范围) |
| AKShare | https://github.com/akfamily/akshare | pushed 2026-12-23 | 23,876 | MIT | 是 | 聚合行情/公告接口 | 公告披露时间需自行核对,UNVERIFIED | n/a | 低 | 推荐:取数/辅助 |
| cninfo 公告爬虫 | GitHub 搜到 QuickStars/Cninfo-announcement-crawler(0 stars,2023-11)、Loveca/cninfo-announcement-crawler(0 stars,2025-06) | 见左 | 0 | NOASSERTION / 无 | UNVERIFIED(未试跑) | 是(巨潮公开) | 好:公告有披露日期;须使用披露时间而非报告期 | n/a | 中,建议自写 | 无成熟项目,建议自写最小爬虫,遵守站点条款与限频 |

支撑工具(基础设施):FlagEmbedding(FlagOpen,MIT,pushed 2026-10-27,12,438 stars)、mteb(Apache-2.0,pushed 2026-12-24,3,555)、sentence-transformers(Apache-2.0,pushed 2026-12-24,19,423)、vLLM(Apache-2.0,pushed 2026-12-24,99,509)。

文本+价格联合预测的成熟开源仓库:本次搜索未发现可直接复用的 A 股项目,标记为 UNVERIFIED(未找到)。

## 2. 模型候选表

完整字段见 `model_candidates.csv`。摘要:

### Embedding

| 模型 | 参数 | 发布(HF createdAt) | license | 上下文 | 已读指标 | fp16 显存(估算) | T4 |
|---|---|---|---|---|---|---|---|
| BAAI/bge-m3 | ~0.57B(精确值 UNVERIFIED) | 2024-01-27 | MIT | 8192 | 卡片无 C-MTEB 表 | ~1.2GB | 可,T4 友好 |
| Qwen3-Embedding-0.6B | 0.596B | 2025-06-03 | Apache-2.0 | 32k | C-MTEB mean(task) 66.33(官方) | ~1.2GB | 可 |
| Qwen3-Embedding-4B | 4.02B | 2025-06-03 | Apache-2.0 | 32k | C-MTEB 72.27(官方) | ~8GB | 可(短序列/小批) |
| Qwen3-Embedding-8B | 7.57B | 2025-06-03 | Apache-2.0 | 32k | C-MTEB 73.84;MTEB 多语言榜 2025-06-05 第 1,70.58(官方) | ~15GB | T4 不可靠;用 L4/A100 |
| gte-multilingual-base | 0.305B | 2024-07-20 | Apache-2.0 | 8192(UNVERIFIED) | 卡片含 C-MTEB 元数据,未汇总 | ~0.6GB | 可 |
| multilingual-e5-large-instruct | 0.56B | 2024-02-08 | MIT | UNVERIFIED | C-MTEB 58.08(Qwen 卡引用) | ~1.1GB | 可,中文偏弱 |
| jina-embeddings-v5-text-small | 0.596B | 2026-01-22 | CC-BY-NC-4.0 | UNVERIFIED | 未读 | ~1.2GB | 非商用 license |
| Conan-embedding-v2 | UNVERIFIED | 2025-04-10 | Apache-2.0 | UNVERIFIED | 未读到 | UNVERIFIED | 下载数显示 0,不推荐 |
| google/embeddinggemma-2 | UNVERIFIED | 2026-09-14 | Apache-2.0 | UNVERIFIED | 未读 | UNVERIFIED | 中文/金融表现未验证 |

关于"2026 年底更新的中文 SOTA":HF 趋势搜索(embedding,按 trendingScore)前 25 个里,新近模型有 embeddinggemma-2(2026-09)、jina-embeddings-v5.1-omni(2026-11,CC-BY-NC)、Konan-Embedding-21(2026-12)、tencent WeMM-Embedding-Omni-0.9B(2026-12)。未读到它们的 C-MTEB / FinMTEB 成绩,因此不能声称谁是当前中文 SOTA。UNVERIFIED。HF 上 mteb/leaderboard space 最后修改 2026-12-24,榜单本身未打开读取。

### LLM(Colab 可用范围)

| 模型 | 参数 | 发布 | license | 上下文 | fp16 权重(估算) | int4(估算) | T4 16GB |
|---|---|---|---|---|---|---|---|
| Qwen3.5-2B | 2.27B | 2026-02-28 | Apache-2.0 | 262k(系列) | ~4.5GB | ~1.5GB | 可 |
| Qwen3.5-4B | 4.66B(含视觉编码器) | 2026-02-27 | Apache-2.0 | 262k(系列) | ~9.3GB | ~3GB | 可,vLLM 需最新/nightly |
| Qwen3.5-9B | 9.65B | 2026-02-27 | Apache-2.0 | 262,144 原生,YaRN 到 1,010,000(官方) | ~19.3GB(官方文件大小) | ~5.5-6GB | fp16 放不下;int4/fp8 可 |
| Qwen3-4B-Instruct-2507 | 4.02B | 2025-08-05 | Apache-2.0 | UNVERIFIED | ~8GB | ~2.5GB | 可,非思考模式,稳定 |
| Qwen3-8B | 8.19B | 2025-04-27 | Apache-2.0 | 32,768,YaRN 131,072(官方) | ~16.4GB | ~5GB | fp16 不可;int4 可 |
| Qwen3-14B | 14.77B | 2025-04-27 | Apache-2.0 | 32k(系列) | ~29.5GB | ~9GB | L4 int8/A100 |
| Qwen3.8-27B | 27.8B | 2026-08-05 | Apache-2.0 | UNVERIFIED | ~55.6GB | ~15GB | A100 / 量化 |
| Qwen3.6-27B | 27B(名称) | 2026-04-21 | Apache-2.0 | UNVERIFIED | ~54GB | ~15GB | A100 / 量化 |
| Qwen4-35B-A3B | 35B MoE | 2026-12-03 | Apache-2.0 | UNVERIFIED | ~70GB | ~20GB | 仅 A100,且太新 |
| DeepSeek-V4.1-Flash-1214 | UNVERIFIED | 2026-12-12 | MIT | UNVERIFIED | 太大 | - | 不可 |
| GLM-5.4 / 5.3-Flash | UNVERIFIED | 2026-12-01 / 2026-08-25 | other / MIT | UNVERIFIED | - | - | 未验证大小,不推荐 |
| InternLM3-8B-Instruct | 8.80B | 2025-01-13 | Apache-2.0 | UNVERIFIED | ~17.6GB | ~5.5GB | int4 |
| DeepSeek-R1-Distill-Qwen-7B | 7.62B | 2025-01-20 | MIT | UNVERIFIED | ~15.2GB | ~4.5GB | 勉强,输出啰嗦 |

结论:HF 上 Qwen 官方最新是 Qwen4-35B-A3B(2026-12-03)和 Qwen3.8 系列;所读到的最新 40 个 Qwen 仓库中,没有 Qwen3.8 小尺寸。可用于 T4 的最新小模型是 Qwen3.5 的 0.8B/2B/4B/9B(2026-02)。

吞吐:本次未读到任何官方发布的吞吐数字。所有速度结论需在 Colab 上实测,不在此给估算数。

## 3. 训练截止时间与未来信息污染风险

事实(已读):
- 读取的模型卡(Qwen3.8-27B、Qwen3.5-4B/9B、Qwen3-4B-Instruct-2507、Qwen3-Embedding-0.6B/8B、Conan-embedding-v2、jina v5、gte-multilingual-base、bge-m3)均未出现 cutoff / knowledge date 字样(正则匹配 cutoff|cut-off|knowledge date|training data until 无命中)。因此"训练截止时间"全部 UNVERIFIED。
- 发布日期可作为 cutoff 的上界:模型不可能见过发布日之后的数据。

风险判断(推理,非来源陈述):
1. 回测窗口若覆盖 2023-2025,Qwen3.x/3.5 的预训练语料大概率包含这些时间段的新闻与公告,LLM 可能"记得"某只股票之后的涨跌。对 LLM 抽取任务要避免提示里出现代码、公司名、日期之外会泄露结果的信息;让 LLM 只做"文本内部"的结构化抽取(事件类型、情绪、数字),不让它预测或评价后续表现。
2. Embedding 模型的风险较小,因为输出是向量,下游有监督头在历史窗口内训练,但底座 LLM 同样见过未来文本。bge-m3(2024-01 发布)、bge-large-zh-v1.5(2023-09)、mengzi-bert-base-fin(2022)、finbert-tone-chinese(2024-02)的权重较早,2024 年以后的样本相对更"干净"。Qwen3-Embedding 发布于 2025-06-03,仅 2025-06 以后的样本才可确定是未见过的。
3. 防污染建议:(a) 以模型发布日作为样本外分界,至少保留发布日之后的一段做最终检验;(b) 对 LLM 抽取做"去标识化"版本(隐藏公司名/代码)与原版对比,差异大说明有记忆;(c) 时间切分严格用公告披露日期,训练只用披露日之前;(d) 同时跑一个旧权重基线(bge-m3 或 mengzi),若新模型优势只出现在其发布前的窗口,怀疑污染。
4. 数据集:FinCorpus 截止 2023-09,DuEE-fin 无时间字段,只适合训练/评测抽取能力,不能当 PIT 数据。

## 4. T4 / L4 / A100 适配

- T4(16GB,无 bf16):用 fp16。Qwen3-Embedding 权重为 BF16,加载时转 fp16(数值溢出风险 UNVERIFIED,需实测)。0.6B 嵌入模型和 4B 以下 LLM 可放下。Qwen3.5 系列基于 Gated DeltaNet 混合架构,模型卡要求 vLLM nightly / transformers 主干,T4(compute 7.5)能否运行其内核 UNVERIFIED,先小样本冒烟测试。备用:Qwen3-4B-Instruct-2507(普通 Transformer,vLLM 成熟)。
- L4(24GB):Qwen3-Embedding-4B fp16、Qwen3.5-9B int4/fp8、Qwen3-14B int8 估算可行(估算)。
- A100(40/80GB;具体版本取决于 Colab 分配,UNVERIFIED):Qwen3-Embedding-8B fp16、Qwen3.5-9B fp16(19.3GB 权重+KV)可行。
- 支持情况(已读):Qwen3-Embedding 卡写明 sentence-transformers>=2.7.0、transformers>=4.51.0;Qwen3-8B 卡写明 vllm>=0.8.5;Qwen3.5-9B 卡写明 vLLM 需主干/nightly,并提供 `--language-model-only` 跳过视觉编码器节省显存;bge-m3 HF tags 含 sentence-transformers。vLLM 对 embedding 的支持:Qwen3-Embedding 卡 tags 含 text-embeddings-inference;vLLM embedding 模式本次未验证。
- 本地 CPU:bge-m3 / Qwen3-Embedding-0.6B / finbert-tone-chinese / mengzi-bert 可本地跑(慢)。

## 5. 推荐选型

最小(minimum,10 天内保证出结果)
- 文本特征:BAAI/bge-m3 或 Qwen3-Embedding-0.6B(Apache-2.0,32k 上下文,C-MTEB 66.33),公告/新闻向量 → 降维 → 与量价因子一起进 LightGBM/Qlib。
- 情绪基线:finbert-tone-chinese(0.1B,CPU 可跑)。
- 评估:Qlib + Alphalens。
- 理由:全部 T4 或 CPU 可跑,无架构风险,权重发布较早,污染面较小。

推荐(recommended)
- Embedding:Qwen3-Embedding-0.6B 与 bge-m3 并行比较(同一管线,看 IC 增量);时间允许加 Qwen3-Embedding-4B(C-MTEB 72.27,fp16 约 8GB,T4 可跑短序列)。
- LLM 结构化抽取:Qwen3-4B-Instruct-2507(T4 fp16 可跑,非思考模式,vLLM 支持成熟),用 DuEE-fin 做抽取质量验收;同时在 L4 上尝试 Qwen3.5-4B/9B(int4)作为对比。
- 去标识化对照实验按第 3 节执行。

扩展(extended)
- Qwen3-Embedding-8B(A100,C-MTEB 73.84)、Qwen3.5-9B fp16 / Qwen3-14B、LoRA 微调(参考 FinGPT 流程)、Kronos-small/base 作价量特征、FinMTEB 中文任务做嵌入模型选择。
- 注意 Qwen3.5/3.8/4 的 cutoff 更晚,污染风险更高;只在样本外窗口较短时作为补充。

## 6. 未解决的未知项

1. 所有模型的训练数据截止时间(模型卡未写)。
2. Qwen3.5 混合架构在 T4 上 vLLM / transformers 的实际可运行性与吞吐;所有吞吐数字(官方未读到)。
3. 当前中文 C-MTEB / FinMTEB 的最新榜单第一(榜单未打开读取)。
4. bge-m3 精确参数、Conan-embedding-v2 用法与参数。
5. BBT-Fin、FinMultiTime、成熟的"文本+价格联合预测"A 股仓库、成熟的 cninfo 爬虫:未找到或未验证。
6. DuEE-fin 原始数据 license;FinGPT 对中文的覆盖;Fin-R1 的 license 与卡片内容。
7. Colab 实际分配的 GPU 型号与配额。
