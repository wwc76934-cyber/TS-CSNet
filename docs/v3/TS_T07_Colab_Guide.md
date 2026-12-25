# TS-CSNet V3.0 — TS-T07-G：Colab GPU 算力准备、语料执行包与操作指南

> **对应任务**：`TS-T07-G`（G1–G7）  
> **执行状态声明（诚实披露）**：本阶段已 100% 完成模型版本核查、3 个即开即用 Colab Notebook 编写与结构校验、全部公开文本语料打包及 SHA-256 清单生成，以及本地回传校验导入工具；**Colab 云端 GPU 计算尚未在云端实际执行**（需用户在个人 Google Colab 账户中连接 Drive 并顺序运行 Notebook），绝不将未执行的 GPU 计算报告为已完成。

---

## 1. 当前前沿开源模型核查与版本锁定（G1）

已于 `2026-12-25` 通过 Hugging Face Hub 官方 API 实时核验各候选模型的最新权重提交哈希（Revision Lock）、许可证与任务适配性（遵循“主力模型使用当前前沿中文金融语义强模型 + 保留早期权重作时间记忆污染对照”的原则）：

| 角色 | 模型 ID（Hugging Face） | 锁定 Revision Commit SHA | License | 显存需求 (fp16/bf16) | 选型依据与时间污染控制角色 |
|---|---|---|---|---|---|
| **Embedding 主力** | `Qwen/Qwen3-Embedding-0.6B` | `97b0c614be4d77ee51c0cef4e5f07c00f9eb65b3` | Apache-2.0 | ~2.5 GB（T4 极快） | 新一代多语言/中文长文本嵌入（32K 上下文、1024 维），语义表示能力显著领先旧一代小模型且 T4 吞吐极高 |
| **Embedding 对照（早权重）** | `BAAI/bge-m3` | `5617a9f61b028005a4858fdac845db406aefb181` | MIT | ~2.5 GB（T4 极快） | 2024-01 发布的老权重（8K 上下文、1024 维），既作强跨家族基线，又作 2024–2026 时间记忆污染对照 |
| **Embedding 大模型备选** | `Qwen/Qwen3-Embedding-4B` | `5cf2132abc99cad020ac570b19d031efec650f2b` | Apache-2.0 | ~9 GB（L4/A100 推荐） | 仅当 0.6B 在 DEV 上显著跑赢 B1/B2/B3 后，于 L4/A100 开展高维对照 |
| **LLM 抽取主力** | `Qwen/Qwen3-4B-Instruct-2507` | `cdbee75f17c01a7cc42f958dc650907174af0554` | Apache-2.0 | ~9–11 GB（T4/L4 可跑） | 原生严格 JSON 遵循能力强、中文财经理解优秀、无冗余推理 token 浪费，适合带 `evidence_spans` 逐字约束的结构化抽取 |
| **LLM 抽取备选** | `Qwen/Qwen3-8B` | `b968826d9c46dd6066d109eabc6255188de91218` | Apache-2.0 | ~17 GB（L4 24GB 推荐） | 仅当 4B 在 200 篇审计集上证据支持率 `< 90%` 或反事实敏感度不足时启用 |

---

## 2. 已打包交付的公开文本语料包（G5 & G7）

通过 [v3_t07_09_pack_and_import_colab.py](file:///C:/Users/18137/.gemini/antigravity/worktrees/tscs-alpha/ts_t07_baseline_and/scripts/v3_t07_09_pack_and_import_colab.py)（`--mode pack`）已生成全部 5 份纯净公开披露文本语料及校验清单，存放于本地 `data/text_t07/colab_upload/`（清单副本见 [g5_colab_pack_manifest.json](file:///C:/Users/18137/.gemini/antigravity/worktrees/tscs-alpha/ts_t07_baseline_and/outputs/v3_research/t07/compute/g5_colab_pack_manifest.json)）：

| 文件名 | 文档数 | 体积 | 用途 | SHA-256 指纹（前 16 位） |
|---|---:|---:|---|---|
| `corpus_em_reasons_2010_2025_csi500.jsonl` | **28,656** | 23.62 MB | 中证 500 历史池业绩变动原因全量原文（含 `split_partition` 标记：`WARMUP` / `DEV` / `TEXT_CONFIRM`） | `8c4a593fcae0e06c...` |
| `corpus_em_reasons_2010_2025_anonymized.jsonl` | **28,656** | 22.06 MB | P4 实体匿名化版本（剥离代码/简称/年份，用于记忆污染对照） | `2ef48cfe0c43822b...` |
| `corpus_em_reasons_2026_isolated.jsonl` | **1,625** | 1.67 MB | 2026 物理隔离分区（单独编码、严禁混入 2010–2025 矩阵） | `1e64eacc9a550ce0...` |
| `corpus_cninfo_pdfs_parsed.jsonl` | **367** | 5.77 MB | 巨潮真实 PDF 解析全文（合并 T07 195 份 + T06 去重全文，用于长文本分块池化对比） | `924b0e34a973c56e...` |
| `corpus_llm_audit_200.jsonl` | **300** | 0.23 MB | **严格 DEV 期** LLM 抽取审计集：200 篇原文 + 50 篇 P4 匿名 + 50 篇反事实驱动替换（主营↔一次性） | `1a403f272c1fa243...` |
| `SHA256SUMS.txt` & `pack_manifest.json` | — | < 2 KB | Notebook 自动校验输入完整性用 | — |

**隐私与安全边界保证（G6）**：
- 全部上传包总计仅 **`53.3 MB`**，**100% 为公开上市公司法定披露文本**；
- **零市场价格、零收益标签、零 V2 预测打分、零私有数据、零 API 密钥**；
- 不自动购买 CU、不调用任何外部付费 API、不向第三方平台上传私有数据。

---

## 3. 三个可直接运行的 Colab Notebook（G5）

全部 Notebook 已生成并通过 JSON 结构校验，存放于 `colab/` 目录（构建脚本 [v3_t07_build_colab_notebooks.py](file:///C:/Users/18137/.gemini/antigravity/worktrees/tscs-alpha/ts_t07_baseline_and/scripts/v3_t07_build_colab_notebooks.py)）：

1. **[01_environment_and_benchmark.ipynb](file:///C:/Users/18137/.gemini/antigravity/worktrees/tscs-alpha/ts_t07_baseline_and/colab/01_environment_and_benchmark.ipynb)**（6 单元）：
   - 自动挂载 Google Drive、检测 GPU 型号与显存、锁定依赖版本、核验 `SHA256SUMS.txt`；
   - 在 256 篇真实文档上实测 `Qwen3-Embedding-0.6B` 与 `BAAI/bge-m3` 的最大安全 Batch Size（含 OOM 自动减半恢复）、`docs/s`、`tokens/s`、全量预计耗时与预计 CU 消耗，输出 `benchmark_report.json`。
2. **[02_batch_embeddings.ipynb](file:///C:/Users/18137/.gemini/antigravity/worktrees/tscs-alpha/ts_t07_baseline_and/colab/02_batch_embeddings.ipynb)**（4 单元）：
   - 按 `shard_size = 2048` 顺序编码 `corpus_em_reasons_2010_2025_csi500.jsonl`（原文）、`anonymized`（P4 匿名）、`cninfo_pdfs_parsed`（长文分块平均池化）与 `2026_isolated`；
   - 保留原始 1024 维 `float16` 向量（**不在全样本上做 PCA 降维**；降维严格留到本地滚动训练窗内由 `WalkForwardEmbeddingRidge` 执行）；
   - 每个分片落盘 `shard_XXXXX.npz + .parquet + .done(SHA-256)`，支持任意中断后自动跳过已完成分片续跑，并校验模型/数据指纹冲突。
3. **[03_structured_event_extraction.ipynb](file:///C:/Users/18137/.gemini/antigravity/worktrees/tscs-alpha/ts_t07_baseline_and/colab/03_structured_event_extraction.ipynb)**（6 单元）：
   - 按 G4 11 字段协议（`event_type`, `business_driver`, `operating_direction`, `revenue_driver`, `margin_driver`, `recurring_status`, `cashflow_risk`, `uncertainty`, `statement_basis`, `insufficient_information`, `evidence_spans`）在 `corpus_llm_audit_200.jsonl`（300 条）上运行 `Qwen3-4B-Instruct-2507`；
   - 强制要求 `evidence_spans` 为原文逐字子串、禁止模型补充外部/未来知识；
   - 自动计算 6 项零标签质量指标：JSON 结构有效率、逐字证据支持率、双次运行一致性、P4 匿名化翻转率、反事实驱动替换敏感度（主营↔一次性应翻转 `recurring_status`），以及单篇推理延迟与全量预算估算（**审计达标前不扩跑全量**）。

---

## 4. 预计计算预算与优先级决策（G2 & G6）

基于 `28,656` 篇均值 ~260 汉字（约 180 tokens）的真实语料规模与 T4 (16GB, ~1.9 CU/h) / L4 (24GB, ~4.8 CU/h) 典型吞吐预估（精确值以运行 `01_environment_and_benchmark.ipynb` 实测为准）：

| 优先级 | 任务 | 推荐 GPU | 文档数 | 预计耗时 | 预计 CU 消耗 | 决策门槛 |
|---|---|---|---:|---:|---:|---|
| **P0（最先执行）** | `01_environment_and_benchmark.ipynb` | T4（省额度） | 256 × 2 | 3–5 分钟 | **~0.2 CU** | 获取实测吞吐与安全 Batch Size |
| **P1（核心资产）** | `02_batch_embeddings.ipynb`：`Qwen3-Embedding-0.6B`（原文 + 匿名 + PDF + 2026 隔离） | T4 或 L4 | ~59,300 | T4: 25–45 分钟<br>L4: 10–18 分钟 | **~1.5–2.5 CU** | 产出可永久复用的高维语义向量资产 |
| **P2（早权重对照）** | `02_batch_embeddings.ipynb`：`BAAI/bge-m3`（原文 + 匿名） | T4 或 L4 | ~57,300 | T4: 25–45 分钟<br>L4: 10–18 分钟 | **~1.5–2.5 CU** | 用于跨模型对比与 2024 早权重污染对照 |
| **P3（小规模审计）** | `03_structured_event_extraction.ipynb`：`Qwen3-4B-Instruct-2507`（200 原文 + 50 匿名 + 50 反事实） | L4（优先）或 T4 | 300 | L4: 15–25 分钟<br>T4: 40–60 分钟 | **~2.0–3.0 CU** | 需通过 JSON≥95%、证据支持≥90%、反事实翻转≥80% 才决定是否扩跑 |
| **合计（P0–P3 全套）** | — | — | — | **1.5–2.5 小时** | **~5.5–8.5 CU**（仅占 80 CU 的 ~10%！） | 绝不为了消耗 CU 做无监督 LoRA 或盲目全量 LLM 推理 |

---

## 5. 用户最少操作步骤（仅 4 步）

1. **上传语料文件夹**：将本地 `data/text_t07/colab_upload/` 下的全部 7 个文件（共 `53.3 MB`）上传至个人 Google Drive 目录 `MyDrive/TSCS_V3_T07/input/`。
2. **上传并打开 Notebook**：将 `colab/01_environment_and_benchmark.ipynb`、`02_batch_embeddings.ipynb`、`03_structured_event_extraction.ipynb` 上传至 Google Colab（或直接从 Drive 打开）。
3. **选择 GPU 并顺序运行**：
   - 先用 **T4** 运行 `01` → `02`（全程无需修改任何代码，遇到断连直接重跑即可从断点分片继续）；
   - 再切换 **L4**（或继续 T4）运行 `03` 审计 300 篇抽取样本。
4. **下载并本地校验导入**：将 Drive 中的 `MyDrive/TSCS_V3_T07/output/` 下载到本地任意目录（如 `D:\Downloads\t07_colab_out`），在仓库根目录执行一条命令完成 SHA-256 核验与防冲突导入：
   ```powershell
   python -B scripts\v3_t07_09_pack_and_import_colab.py --mode import --src D:\Downloads\t07_colab_out
   ```
   导入后，本地即可直接调用 [WalkForwardEmbeddingRidge](file:///C:/Users/18137/.gemini/antigravity/worktrees/tscs-alpha/ts_t07_baseline_and/tscs_alpha/v3/text_features/earnings_quality.py) 在 DEV（2013–2021）开展 B4 严格滚动训练窗内降维对比（无需再动用云端 GPU）。
