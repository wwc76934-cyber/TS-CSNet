# TS-T08-D：Colab 第一轮实测执行、纯 DEV 数据包与双模型语义资产生产报告

> **打包脚本**：[v3_t08_00_build_colab_pack_v2.py](file:///C:/Users/18137/.gemini/antigravity/worktrees/tscs-alpha/ts_t07_baseline_and/scripts/v3_t08_00_build_colab_pack_v2.py) | **本地导入校验脚本**：[v3_t08_09_import_colab_outputs.py](file:///C:/Users/18137/.gemini/antigravity/worktrees/tscs-alpha/ts_t07_baseline_and/scripts/v3_t08_09_import_colab_outputs.py) | **CLI 执行器**：`scripts/colab_runners/stage1..stage4`  
> **实测产物清单**：[d5_dev_pack_audit.json](file:///C:/Users/18137/.gemini/antigravity/worktrees/tscs-alpha/ts_t07_baseline_and/outputs/v3_research/t08/compute/d5_dev_pack_audit.json) | [d1_colab_stage1_summary.json](file:///C:/Users/18137/.gemini/antigravity/worktrees/tscs-alpha/ts_t07_baseline_and/outputs/v3_research/t08/compute/d1_colab_stage1_summary.json) | [d2_colab_embeddings_summary.json](file:///C:/Users/18137/.gemini/antigravity/worktrees/tscs-alpha/ts_t07_baseline_and/outputs/v3_research/t08/compute/d2_colab_embeddings_summary.json) | [d5_colab_import_report.json](file:///C:/Users/18137/.gemini/antigravity/worktrees/tscs-alpha/ts_t07_baseline_and/outputs/v3_research/t08/compute/d5_colab_import_report.json)  
> **执行状态说明**：TS-T08 第一轮 Colab GPU 实验已于 **2026-12-25** 通过 `google-colab-cli v0.8.1` 在单台 **Tesla T4（14.56 GB VRAM，实时计费 `1.32 CU/hr`）** 上完整执行完毕并完成 SHA-256 回传验收与实例释放（`Active assignments = 0`）。**首轮总计仅消耗 `1.92 CU`（初始 `80.27 CU` → 结束 `78.35 CU`，不足 `6.0 CU` 预算上限的三分之一）**；全量 DEV 7,041 条业绩预告 LLM 推理严格按治理规范保持暂停（`PENDING_ROUND2_APPROVAL`），绝不自动启动第二轮推理。

---

## 一、纯 DEV 专用数据包重建与本地前置修复验收（Part I & II）

在启动 GPU 之前，全部四项本地审计缺陷均已完成修复并经 40/40 项单元测试（含独立临时目录双模拟包端到端验通）确认通过：

1. **严格纯 DEV 隔离（Part I）**：新建 `data/text_t08/colab_upload_dev/`（总计 `25.834 MB`，压缩上传包 `5.97 MB`），彻底剥离全部 `2022–2025 TEXT_CONFIRM` 与 `2026` 样本；`EmbeddingRunner`、全部 3 份 Notebook（[01](file:///C:/Users/18137/.gemini/antigravity/worktrees/tscs-alpha/ts_t07_baseline_and/colab/01_environment_and_benchmark.ipynb)、[02](file:///C:/Users/18137/.gemini/antigravity/worktrees/tscs-alpha/ts_t07_baseline_and/colab/02_batch_embeddings.ipynb)、[03](file:///C:/Users/18137/.gemini/antigravity/worktrees/tscs-alpha/ts_t07_baseline_and/colab/03_structured_event_extraction.ipynb)）与 CLI 执行器均强制校验 `split_partition == "DEV_2013_2021"` 及零收益/经营标签字段。
2. **数据血缘分层**：在 7,041 条 DEV 中证500 业绩预告中显式标注 `formal_operating_wf_2016_2021`（4,618 条）、`valid_csi500_dev_2016_2021_no_f1`（3 条）与 `dev_train_warmup_2013_2015`（2,420 条）。
3. **282 篇风险公告 PDF 正文 1:1 映射修复（Part II）**：追查确认原 T08-00 早于 T08-06 风险 PDF 下载执行导致旧包仅匹配 2 篇；现已重新解析 `data/text_t08/raw/risk_pdfs/` 磁盘上全部 300 份 PDF，确认 **282/282 篇（解析通过率 `94.0%`，失败率 `6.0%`，精确正文重复率 `0.71%`）** 与 `h1_dev_risk_events_full.parquet` 精确 1:1 对齐，并按同样本严格拆分为 `title_only`、`body_only` 与 `title_body` 三套语料（`29.43%` 超 1,024 Token、`6.74%` 超 2,048 Token）。
4. **长文本分块与聚合方案**：Embedding 采用 `tok_slide_v2_max1024_ov64_cap32` 滑窗全覆盖 + Token 长度加权均值 L2 聚合（`truncation_or_cap_rate = 0.0%`，零静默截断！）；Stage 4 风险 LLM 对 `<=5,500` 字使用 100% 全文（占 `97.5%`），超长公告采用“开头 1,800 字 + 中段高风险密度段落 + 结尾 1,200 字”并记录真实字符覆盖率（均值 `98.21%`）。

| 纯 DEV 语料文件（`data/text_t08/colab_upload_dev/`） | 样本量 | 分区校验 | 体积 | 用途 |
| :--- | :---: | :---: | :---: | :--- |
| `tscs_v3_colab_code.zip` | 10 源码文件 | — | 23.0 KB | 零 GitHub 依赖自包含代码包 |
| `dev_forecasts_orig_7041.jsonl` | 7,041 | `DEV_2013_2021` | 5.29 MB | DEV 中证500 业绩预告原文 |
| `dev_forecasts_p4_anon_7041.jsonl` | 7,041 | `DEV_2013_2021` | 5.42 MB | P4 实名/子公司/代码/年份匿名版（54.3% 实质修改） |
| `dev_forecasts_p5_denum_7041.jsonl` | 7,041 | `DEV_2013_2021` | 5.39 MB | P5 去数值纯语义版（68.0% 实质修改） |
| `dev_risk_titles_all_4256.jsonl` | 4,256 | `DEV_2013_2021` | 1.91 MB | DEV 全量风险公告标题 |
| `dev_risk_matched282_title_only.jsonl` | 282 | `DEV_2013_2021` | 0.16 MB | 282 篇同样本风险标题 |
| `dev_risk_matched282_body_only.jsonl` | 282 | `DEV_2013_2021` | 1.37 MB | 282 篇已验证风险 PDF 完整正文 |
| `dev_risk_matched282_title_body.jsonl` | 282 | `DEV_2013_2021` | 1.39 MB | 282 篇标题 + 正文联合 |
| `dev_risk_llm_explore_120.jsonl` | 120 | `DEV_2013_2021` | 0.67 MB | Stage 4 分层风险 PDF 正文抽取样本（纯 PIT 抽样） |
| `dev_llm_audit_t08_400_v2.jsonl` | 400 | `DEV_2013_2021` | 0.45 MB | 修复版 400 条审计集（4 组扰动均 50/50=100% 修改，含全部 100 条 E3 样本） |

---

## 二、GPU 型号调度说明与 Stage 1 关键工程发现

1. **L4 / A100 CLI 503 根因与 T4 切换批准**：通过 `google-colab-cli v0.8.1` 实测确认，Colab 上游存在已知 CLI 分配问题（`googlecolab/google-colab-cli` issues #282 / #292），导致 `--gpu L4` 与 `--gpu A100` 在 `POST /tun/m/assign` 精确 30 秒处返回 `HTTP 503`，而 `--gpu T4` 可在 2.9 秒内稳定分配且实时费率仅 **`1.32 CU/hr`**。经用户明确确认后，改用单台 Tesla T4 全自动执行首轮 Stage 1–4。
2. **Stage 1 重大性能发现（PyTorch 2.14 + T4 软件模拟 `bfloat16` 陷阱）**：
   - Stage 1 首次测试暴露 `torch.cuda.is_bf16_supported()` 在 Tesla T4（Turing SM 7.5，无硬件 BF16 张量核）上返回 `True`，导致模型以软件模拟 BF16 运行慢了约 10 倍（`Qwen3-4B` 仅 `15 tok/s`、`Qwen3-Emb` 仅 `4.5 docs/s`）；
   - 修复为仅在 Ampere+（`SM >= 8.0`）启用 `bfloat16`、T4 强制使用硬件 **`float16`** 张量核 + **按文本长度排序分批** 后，吞吐量飙升 **7.5×–15.4×**，且全部向量 100% 有限（零 NaN/Inf，L2 范数严格为 `1.0000`）：

| 模型 | 官方 Revision | T4 模拟 `bf16` | **T4 硬件 `fp16` + 长度排序** | 加速比 | 数值有限性 |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `Qwen/Qwen3-Embedding-0.6B` | `97b0c614be4d` | 4.5 docs/s (752 tok/s) | **43.3 docs/s (3,064 tok/s)** | **9.6×** | `finite=True` |
| `BAAI/bge-m3` | `5617a9f61b02` | 6.5 docs/s (1,087 tok/s) | **100.3 docs/s (7,360 tok/s)** | **15.4×** | `finite=True` |
| `Qwen/Qwen3-4B-Instruct-2507` | `cdbee75f17c0` | 0.04 docs/s (15 tok/s) | **0.30 docs/s (104 gen_tok/s)** | **7.5×** | `JSON=8/8, Schema=8/8` |

---

## 三、Stage 2 双模型 14 项 DEV Embedding 生产实测汇总

全部 14 项任务（7 套纯 DEV 语料 × 2 冻结模型）在单台 T4 上累计耗时 **26.5 分钟（`1,588.2s`，仅消耗 `0.55 CU`）**，所有分片通过 SHA-256 核验与 Token 加权分块聚合并已导入 `data/text_t08/colab_imported/embeddings/`：

| 语料任务 | 样本量 | `Qwen3-Embedding-0.6B`（1024d, `last`, `left`）耗时 / 多块率 / 最大 Token / 截断率 | `BAAI/bge-m3`（1024d, `cls`, `right`）耗时 / 多块率 / 最大 Token / 截断率 | 文档覆盖率 |
| :--- | :---: | :---: | :---: | :---: |
| `dev_forecasts_orig` | 7,041 | 328.9s / 0.09% / 1,162 / **0.0%** | 146.0s / 0.07% / 1,165 / **0.0%** | **100.0%** |
| `dev_forecasts_p4_anon` | 7,041 | 328.8s / 0.06% / 1,154 / **0.0%** | 148.3s / 0.09% / 1,182 / **0.0%** | **100.0%** |
| `dev_forecasts_p5_denum` | 7,041 | 303.3s / 0.04% / 1,059 / **0.0%** | 151.5s / 0.09% / 1,189 / **0.0%** | **100.0%** |
| `dev_risk_titles_all` | 4,256 | 15.2s / 0.00% / 49 / **0.0%** | 7.8s / 0.00% / 51 / **0.0%** | **100.0%** |
| `dev_risk_matched282_title` | 282 | 1.1s / 0.00% / 41 / **0.0%** | 0.5s / 0.00% / 40 / **0.0%** | **100.0%** |
| `dev_risk_matched282_body` | 282 | 48.0s / **20.21%** (393 块) / 16,017 / **0.0%** | 20.5s / **19.15%** (379 块) / 10,561 / **0.0%** | **100.0%** |
| `dev_risk_matched282_title_body` | 282 | 48.1s / **20.92%** (396 块) / 16,038 / **0.0%** | 20.6s / **19.86%** (381 块) / 10,583 / **0.0%** | **100.0%** |

---

## 四、第一轮实际 CU 消耗核算与第二轮扩大推理成本估算

| 阶段 | 执行内容 | 实际耗时 | 阶段 CU 消耗 | 结束后余额 |
| :--- | :--- | :---: | :---: | :---: |
| 启动前基线 | 零活跃实例 | — | `0.00 CU` | **`80.27 CU`** |
| **Stage 1 + 1b** | 环境校验、三模型下载、模拟 bf16 诊断 + 硬件 fp16 实测 | 7.9 min | `0.16 CU` | `80.11 CU` |
| **Stage 2** | `Qwen3-Emb-0.6B` + `BAAI/bge-m3` 全部 14 项 DEV 任务（52,494 文档次） | 26.7 min | `0.55 CU` | `79.56 CU` |
| **Stage 3** | `Qwen3-4B-Instruct-2507` 400 条修复审计集 + 50 重复（450 次推理，bs=8） | 34.1 min | `0.78 CU` | `78.78 CU` |
| **Stage 4 + 回传释放** | `Qwen3-4B` 120 篇风险 PDF 10 字段抽取（bs=4）+ 179.47 MB 打包下载 + `colab stop` | 17.2 min | `0.43 CU` | **`78.35 CU`** |
| **第一轮合计** | **全套 Stage 1–4 完整落盘并校验，`Active assignments = 0`** | **85.9 min** | **`1.92 CU`（上限 6.0 CU）** | **`78.35 CU`** |

### 第二轮潜在扩大推理的实测成本估算（供审批决策，**未自动启动**）
基于 T4 实测吞吐率（短预告 `0.24 docs/s`、长风险 PDF `0.165 docs/s`，费率 `1.32 CU/hr`）：
- **若扩大至全量 DEV 7,041 条业绩预告 LLM 抽取（`M7`）**：需约 **`8.15 小时` ≈ `10.8–11.5 CU`**（T4）；
- **若扩大至全量 DEV 1,053 条实质风险 PDF 解析 + LLM 抽取（推荐最高 ROI 方向）**：需约 **`1.8 小时` ≈ `2.4–2.8 CU`**（T4）；
- **若仅抽跑 2,000 条高分歧/混合原因 DEV 业绩预告子集以检验 M7**：需约 **`2.3 小时` ≈ `3.0–3.5 CU`**（T4）。
