# TS-T08-D：Colab 算力准备、开放权重模型选型与语义资产生产报告

> **打包脚本**：[v3_t08_00_build_colab_pack_v2.py](file:///C:/Users/18137/.gemini/antigravity/worktrees/tscs-alpha/ts_t07_baseline_and/scripts/v3_t08_00_build_colab_pack_v2.py) | **本地导入校验脚本**：[v3_t08_09_import_colab_outputs.py](file:///C:/Users/18137/.gemini/antigravity/worktrees/tscs-alpha/ts_t07_baseline_and/scripts/v3_t08_09_import_colab_outputs.py)  
> **交付清单**：[d5_colab_pack_t08_manifest.json](file:///C:/Users/18137/.gemini/antigravity/worktrees/tscs-alpha/ts_t07_baseline_and/outputs/v3_research/t08/compute/d5_colab_pack_t08_manifest.json)  
> **执行状态说明**：Colab GPU 交付包、3 份免改代码 Notebook 及独立代码依赖包已 **100% 构建、沙盒导入与 AST 核验完毕并先行交付用户执行**；Colab 远端 GPU 推理任务（`Qwen3-Embedding-0.6B`、`BAAI/bge-m3`、`Qwen3-4B-Instruct-2507`）当前状态诚实标注为 **`PENDING_USER_COLAB_EXECUTION`**；与此同时，本地 CPU 已完成轻量化中文冻结 Embedding 原型 **`BAAI/bge-small-zh-v1.5`** 的全量 DEV（`7,041 × 3` 变体 + 400 条 E5 审计集）实测编码，为 TS-T08-E/F/G 提供真实经验 Embedding 基线。

---

## 一、Colab 运行前专项审查（TS-T08-D1）

对 TS-T07 交付的 3 份 Notebook 与仓库环境执行了全面预检，共排除并修复以下潜在阻塞点：

| 审查项 | 核查结果 | TS-T08 工程加固 |
| :--- | :--- | :--- |
| GitHub 仓库访问权限 | `https://github.com/wwc76934-cyber/TS-CSNet` 实测公开（HTTP 200），但为消除网络波动/权限风险 | 额外打包自包含 **`tscs_v3_colab_code.zip`（12 KB, 7 文件）**，Notebook 优先解压本地 zip，**完全零 GitHub 依赖**，并在隔离临时目录实测导入与 schema 校验通过 |
| Notebook 语法与单元依赖 | 逐单元 AST 解析验证 | 3 份 Notebook 全部 **AST 100% 通过**（`01`: 3 code cells、`02`: 3 code cells、`03`: 5 code cells） |
| Embedding Pooling 与 Padding | Qwen3-Embedding 属 Decoder-Only Causal LM，last-token pooling 必须配 **`padding_side="left"`** | 已在 [runner.py](file:///C:/Users/18137/.gemini/antigravity/worktrees/tscs-alpha/ts_t07_baseline_and/tscs_alpha/v3/embeddings/runner.py) 显式强制 `padding_side="left"`（last pooling）与 `"right"`（CLS/mean pooling），并在 manifest 记录 `tokenizer_revision / padding_side / chunking_version / normalization="l2" / embedding_dimension / created_at` |
| 断点续传与 OOM 恢复 | 防止 Colab 断连/超限浪费 CU | Embedding 支持分片 `.done` 跳过与 OOM 自动减半 batch size；LLM 抽取支持逐条 JSONL 追加续跑 |
| 数据分区与隐私合规 | 确认零私有行情、零持仓、零凭证 | 100% 公开公司公告与开源代码；2026 隔离分区独立打包，禁止参与 DEV 拟合 |

---

## 二、开放权重模型实时选型审计（TS-T08-D2）

在运行前通过 Hugging Face Hub API 实时核验各候选模型的官方模型卡、精确 commit revision、开源协议与发布日期（绝不虚构模型版本或训练截止日）：

| 角色 | 模型 ID | 官方 Commit Revision | 发布日期 | 协议 | 显存/架构定位 | 预训练污染风险标记（对 2013–2021 DEV） |
| :--- | :--- | :--- | :---: | :---: | :--- | :---: |
| **Colab 主力中文 Embedding** | `Qwen/Qwen3-Embedding-0.6B` | `97b0c614be4d77ee51c0cef4e5f07c00f9eb65b3` | 2025-06-03 | Apache-2.0 | 0.6B / 1024d / 32K ctx / T4 极速 | **TRUE**（须配合 P4/P5 审计） |
| **Colab 跨代际对照 Embedding** | `BAAI/bge-m3` | `5617a9f61b028005a4858fdac845db406aefb181` | 2024-01-27 | MIT | 0.56B / 1024d / 8K ctx / 稳健多语对照 | **TRUE** |
| **本地 CPU 实测 Embedding 原型** | `BAAI/bge-small-zh-v1.5` | 本地 HF 自动解析锁定 | 2023-09-12 | MIT | 24M / 512d / 512 ctx / CPU 25.9 docs/s | **TRUE** |
| **Colab 主力结构化抽取 LLM** | `Qwen/Qwen3-4B-Instruct-2507` | `cdbee75f17c01a7cc42f958dc650907174af0554` | 2025-08-05 | Apache-2.0 | 4B / 256K ctx / 中文 JSON 遵循极强 | **TRUE** |
| **Colab 可选升级备选** | `Qwen/Qwen3-Embedding-4B` / `Qwen/Qwen3-8B` / `Qwen/Qwen2.5-7B-Instruct` | `5cf2132abc99` / `b968826d9c46` / `a09a35458c70` | 2025-06 / 2025-04 / 2024-09 | Apache-2.0 | 需 L4/A100；待 400 条审计通过后再评估是否启用 | **TRUE** |

> **选型结论**：经实时核验，`Qwen3-Embedding-0.6B` + `BAAI/bge-m3`（双模型跨年代 Embedding 对照）与 `Qwen3-4B-Instruct-2507`（轻量高效 4B 中文 JSON 抽取）在 T4/L4 性价比与开源复现性上仍为当前最优主力组合，无需盲目扩大至 8B/14B 消耗额度；且坚持“先 400 条分层质量与污染审计、达标后再放开全量”的额度纪律。

---

## 三、TS-T08 Colab 交付包清单（`data/text_t08/colab_upload/`，总计 `76.74 MB`）

| 文件名 | 样本量 / 文件数 | 体积 | SHA-256 前 16 位 | 用途 |
| :--- | :---: | :---: | :--- | :--- |
| `tscs_v3_colab_code.zip` | 7 个源码文件 | 12.2 KB | `2215d238bd94a988` | 零 GitHub 依赖自包含代码包 |
| `corpus_em_reasons_2010_2025_csi500.jsonl` | 28,656 条 | 23.62 MB | `8c4a593fcae0e06c` | 业绩变化原因原文（复用 T07） |
| `corpus_em_reasons_2010_2025_anonymized.jsonl` | 28,656 条 | 22.06 MB | `2ef48cfe0c43822b` | P4 去企业身份/代码/年份匿名语料 |
| `corpus_em_reasons_2010_2025_denumeric.jsonl` | 28,656 条 | 21.93 MB | `cc4680e7d9fd1c16` | **新增 P5 去数值纯语义语料** |
| `corpus_em_reasons_2026_isolated.jsonl` | 1,625 条 | 1.67 MB | `1e64eacc9a550ce0` | 2026 独立隔离分区（严禁参与 DEV 拟合） |
| `corpus_cninfo_pdfs_parsed.jsonl` | 367 条 | 5.77 MB | `924b0e34a973c56e` | 已解析巨潮公告 PDF 正文 |
| `corpus_risk_notices_dev_2013_2021.jsonl` | 3,599 条 | 1.35 MB | `f5c6c66069345bdb` | **新增 DEV 重大风险公告语料** |
| `corpus_llm_audit_t08_400.jsonl` | 400 条 | 0.34 MB | `2dc44d2dde350f97` | **新增 E3/E5 审计集**（200 原文 + 50 匿名 + 50 去数值 + 50 反事实 + 50 身份对调） |
| `SHA256SUMS.txt` + `pack_manifest.json` | 校验清单 | ~3 KB | — | 上云前与回传后指纹一致性验证 |

---

## 四、8 项标准执行步骤与本地一键回传校验（TS-T08-D5）

1. **上传目录**：将本地 `C:\Users\18137\.gemini\antigravity\worktrees\tscs-alpha\ts_t07_baseline_and\data\text_t08\colab_upload\` 内全部 10 个文件上传至 Google Drive 的 `MyDrive/tscs_v3/t08_pack/`。
2. **Notebook 顺序**：
   - [01_environment_and_benchmark.ipynb](file:///C:/Users/18137/.gemini/antigravity/worktrees/tscs-alpha/ts_t07_baseline_and/colab/01_environment_and_benchmark.ipynb)（T4，约 8–12 分钟 / 0.3–0.5 CU，全部单元 `Run all`）；
   - [02_batch_embeddings.ipynb](file:///C:/Users/18137/.gemini/antigravity/worktrees/tscs-alpha/ts_t07_baseline_and/colab/02_batch_embeddings.ipynb)（T4，约 1.2–2.0 小时 / 2.5–4.5 CU，按 P0–P3 顺序批量产出双模型 Embedding）；
   - [03_structured_event_extraction.ipynb](file:///C:/Users/18137/.gemini/antigravity/worktrees/tscs-alpha/ts_t07_baseline_and/colab/03_structured_event_extraction.ipynb)（L4 优先或 T4，约 20–35 分钟 / 1.0–2.0 CU，**首轮务必保持 `RUN_FULL_DEV_EXTRACTION = False`** 仅执行 400 条审计语料）。
3. **回传与一键校验导入**：将 `MyDrive/tscs_v3/t08_output/` 整体下载至本地任意目录 `<download_dir>` 后执行：
   ```powershell
   python -B scripts\v3_t08_09_import_colab_outputs.py --src <download_dir>
   ```
   脚本自动执行 SHA-256 核验、Embedding 维度/行数/NaN/范数检验、版本冲突拒绝以及 LLM 输出 4 级质量审计，并落盘至 `data/text_t08/colab_imported/`，随后重新运行 `v3_t08_04` 与 `v3_t08_05` 即可无缝纳入 `Qwen3-Embedding-0.6B / bge-m3 / Qwen3-4B` 结果。
4. **中断/OOM 恢复**：所有任务均带 `.done` 分片跳过与逐条断点续传，重连后直接再次 `Run all` 即可。

---

## 五、本地已完成的冻结语义资产（TS-T08-D3 本地原型）

在等待 Colab GPU 执行期间，本地 CPU 已完成 **`BAAI/bge-small-zh-v1.5`**（512 维，CLS 池化，L2 归一化）对 DEV 全量 7,041 条业绩预告事件的三套平行向量表征编码，存储于 `data/text_t08/embeddings_local/`（带完整 manifest 与 `document_ids_sha256` 校验）：
- `bge_small_zh_dev_orig.npy`（`7,041 × 512`, 原文）
- `bge_small_zh_dev_p4_anon.npy`（`7,041 × 512`, P4 实体与年份匿名版）
- `bge_small_zh_dev_p5_denum.npy`（`7,041 × 512`, P5 去数值纯语义版）

这些资产已直接用于 TS-T08-E5 污染审计、TS-T08-F（`M6` Embedding 增量验证与 PCA/PLS/Prototype 压缩对比）及 TS-T08-G（`G3/G4` 两阶段组合融合），同时明确保留 **Colab 大模型（`Qwen3-Embedding-0.6B`、`bge-m3`、`Qwen3-4B-Instruct-2507`）尚未完成实测** 的诚实边界。
