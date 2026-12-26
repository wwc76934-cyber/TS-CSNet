# TS-CSNet V3.0 — TS-T09 Google Colab 算力账本、模型吞吐实测与工程复盘报告

**研究模块**：`TS-T09-D / E / F / J`（Colab GPU 全周期计算审计、量化保真度、vLLM 4× 提速复盘与预算管控）  
**自治预算上限**：`<= 35.00 CU`（起始余额 `78.35 CU`，硬安全底线 `>= 43.35 CU`）  
**最终实测余额**：**`52.72 CU`**（`Active assignments: 0`，`Usage rate: 0.00/hr`）  
**TS-T09 累计总消耗**：**`25.63 CU`**（较预算上限节省 **`9.37 CU`**，占比 `73.2%`）  
**核心工程代码**：[`colab/t09_gpu_runners/run_vllm_t09.py`](../../colab/t09_gpu_runners/run_vllm_t09.py)、[`colab/t09_gpu_runners/exec_vllm_slice.py`](../../colab/t09_gpu_runners/exec_vllm_slice.py)、[`colab/t09_gpu_runners/run_round_c_vllm_all.ps1`](../../colab/t09_gpu_runners/run_round_c_vllm_all.ps1)

---

## 一、全周期算力账本（Round-A 至 Round-C 完整核对）

本阶段严格执行“先小规模实测测速、再头对头盲审选型、最后规模化全量推理”的三阶段算力治理流程，且所有上传语料均通过 DEV 隔离校验（`max_pub_date = 2021-12-30`，零未来标签、零 `2022–2026` 文本）。

| 阶段 / 任务 | GPU 与计费率 | 推理引擎与精度 | 完成规模 | 实测吞吐 | 单千篇成本 (CU/1k) | 实耗 CU | 阶段末余额 (CU) |
|---|---|---|---|---|---|---:|---:|
| **起始基线（承接 T08 Round-1）** | — | — | — | — | — | `0.00` | **`78.35`** |
| **Round-A**：双模型滑窗长文本 Embedding | T4 (`1.32/hr`) | PyTorch `fp16` (512-tok chunk) | `1,494 × 3` 视图 × 2 模型（`8,964` 篇） | `~15.2 docs/s` | `0.025` | `0.22` | `78.13` |
| *早期教训*：`nohup` 后台空转回收（`c4d09d`） | T4 (`1.32/hr`) | 后台进程致内核空闲断连 | 已作废（0 产出） | — | — | `0.44` | `77.69` |
| **Round-B1**：`Qwen3-4B-Instruct-2507` 头对头 + 重复 + 污染 + 量化校验 | T4 (`1.32/hr`) | HF `transformers` (`fp16` + `nf4` 30篇) | `670` 次推理（R0/R1/R5/Rep40/F4/Q30） | `49.6–51.2 tok/s` (`fp16`) | `2.90–3.01` | `1.98` | `75.71` |
| **Round-B2/B3**：`Qwen2.5-7B (nf4)` + `Qwen3-8B (nf4)` 头对头 + 污染 | T4 (`1.32/hr`) | HF `transformers` + `bitsandbytes` 4-bit NF4 | `800` 次推理（2.5-7B R0/R5/F4; 8B R5/F4） | `11.7–17.7 tok/s` | `7.38–11.24` | `7.26` | `68.45` |
| **Round-C 早期探索与架构切换**：T4 HF NF4 264 篇试跑 + L4/A100/G4 容量探测 (503) + T4 vLLM 双模型 30 篇测速 | T4 (`1.32/hr`) | HF NF4 (`0.040 docs/s`) → 切换至 vLLM AWQ/FP16 (`0.158 docs/s`) | 264 篇 NF4 断点 + 60 篇 vLLM 测速 | `13.0 → 54.8 tok/s` (**4.2×**) | `9.17 → 2.33` (**-75%**) | `3.90` | `64.55` |
| **Round-C1 (`M8` 主模型)**：`Qwen/Qwen3-8B-AWQ` `R5_HYBRID` 全量 DEV | T4 (`1.32/hr`) | **vLLM `dtype=half` (`MarlinLinearKernel` + `TRITON_ATTN`)** | **`1,494 / 1,494`**（4 切片，0 失败） | `48.8–54.9 tok/s` (`0.147 docs/s`) | **`2.50`** | **`4.02`** | `60.53` |
| **Round-C2 (`M7` 同模型消融)**：`Qwen/Qwen3-8B-AWQ` `R0_NONE` 全量 DEV | T4 (`1.32/hr`) | **vLLM `dtype=half` (`awq`)** | **`1,494 / 1,494`**（4 切片，0 失败） | `52.3–58.3 tok/s` (`0.157 docs/s`) | **`2.33`** | **`3.74`** | `56.79` |
| **Round-C3 (`Q3` 规模消融)**：`Qwen/Qwen3-4B-Instruct-2507` `R5_HYBRID` 全量 DEV | T4 (`1.32/hr`) | **vLLM `dtype=half` (原生 `fp16`)** | **`1,494 / 1,494`**（4 切片，0 失败） | `51.9–55.9 tok/s` (`0.141 docs/s`) | **`2.60`** | **`4.07`** | **`52.72`** |
| **TS-T09 总计（实测对账一致）** | — | — | **8,964 向量编码 + 6,012 次正式 LLM 推理** | — | — | **`25.63`** | **`52.72`** |

---

## 二、关键工程实证与 T4 硬件优化复盘

### 2.1 为何放弃 HuggingFace `bitsandbytes` NF4 并切换至 `vLLM + Qwen3-8B-AWQ`
1. **Turing (`sm_75`) 架构的 NF4 性能瓶颈**：在 T4 上，HuggingFace `transformers` + `bitsandbytes` 4-bit NF4 在每个矩阵乘法中均触发高频 FP16 反量化与 Python 调度开销，导致 `Qwen3-8B (nf4)` 仅跑出 `11.7–13.0 tok/s`（`0.033–0.040 docs/s`，高达 `9.2–11.2 CU/千篇`）；若强行跑完三轮全量 1,494 篇，仅算力就需 `~30+ CU` 且耗时超 28 小时。
2. **高阶 GPU 实时容量约束**：尝试申请 L4、A100 与 G4 均返回 Colab 后端 HTTP `503`（瞬时容量不足），及时止损零耗费。
3. **vLLM `MarlinLinearKernel` + 官版 AWQ 突破**：在同台 T4（`1.32 CU/hr`）上启用 `VLLM_USE_V1=0` + `VLLM_ATTENTION_BACKEND=XFORMERS` + `dtype="half"` 加载官方 **`Qwen/Qwen3-8B-AWQ`**（`rev=4da05a8edb55c6046cce958586c33b61da07bb79`），显存占用仅 **`5.71 GiB`**（留出 `6.28 GiB` KV 缓存、支持最高 `11.5×` 并发），实测吞吐飙升至 **`54.8 tok/s`（`0.147–0.157 docs/s`、`2.33–2.52 CU/千篇`）**，甚至**比原生 FP16 的 `Qwen3-4B`（显存 `7.64 GiB`、`2.60 CU/千篇`）更快更省钱**！这一工程切换直接为本项目节省了超过 **`18 CU`** 算力与 **20+ 小时**墙钟时间。

### 2.2 160 篇跨引擎量化保真度审计（`Qwen3-8B-AWQ [vLLM]` vs `Qwen3-8B-NF4 [HF]`）
为防止更换量化格式引入静默语义退化，我们在全部 160 篇 F1 评测集上对 `Qwen3-8B-AWQ (vLLM)` 与 Round-B 的 `Qwen3-8B-NF4 (HF)` 进行了严格同文档对账（[`f2_qwen3_8b_awq_vs_nf4_fidelity_160.json`](../../outputs/v3_research/t09/semantic_eval/f2_qwen3_8b_awq_vs_nf4_fidelity_160.json)）：
- **6 维核心变量非缺失一致率**：均值 **`80.04%`**（事件类型 `90.48%`、披露阶段 `86.39%`、升级方向 `85.03%`、模板判别 `80.27%`、持续经营风险 `70.75%`、严重程度 `67.35%`），远高于小模型 `Qwen3-4B` 从 `fp16` 量化至 `nf4` 时出现的严重坍缩（一致率 `68.33%`、矛盾率暴增至 `50.0%`）。
- **核心抽取质量指标保持完整**：`Qwen3-8B-AWQ R5` 取得 Schema 合法率 **`89.38%`**、精确引用偏移 **`81.25%`**、金额检测 F1 **`0.8088`**（略高于 NF4 的 `0.7887`）、内部矛盾率 **`9.38%`**，且同模型 `R5 vs R0` 升级召回率由 `0.0%` 提升至 `22.5%`、Hybrid 阶段 Macro-F1 由 `0.2494` 提升至 `0.3030`。

### 2.3 WebSocket 55 分钟断连与 `nohup` 空转防护机制
- **根因**：`google-colab-cli` 单次 `exec` 流式连接约 55 分钟会触发 WebSocket 断开；而脱离 Jupyter 内核的 `nohup` 后台进程会被 Colab 判定为空闲并在 ~20 分钟后回收实例。
- **最佳实践固化**：采用 [`run_round_c_vllm_all.ps1`](../../colab/t09_gpu_runners/run_round_c_vllm_all.ps1) + [`exec_vllm_slice.py`](../../colab/t09_gpu_runners/exec_vllm_slice.py)，将全量 1,494 篇切分为 4 个 **375 篇独立前景切片**（每片稳定运行 38–47 分钟，远低于 55 分钟阈值），每片结束后立即同步 JSONL + Manifest 至本地并核对实时余额，全程 12 个切片 **100% 一次通过、零丢数据**，任务结束后自动执行 `colab stop --all` 释放资源。

---

## 三、Round-C 全量资产清单与冻结状态

| 本地产物路径（不入 Git，留存本地数据目录） | 模型与版本 Revision | 检索模式 | 完成篇数 | 全量 JSON 合法率 | 文件大小与 SHA-256 前缀 |
|---|---|---|---:|---:|---|
| `data/text_t09/colab_imported/llm_round_c/winner_full_dev_r5.jsonl` | `Qwen/Qwen3-8B-AWQ` (`4da05a8edb55...`) | `R5_HYBRID` | `1,494 / 1,494` | **`98.19%`** | `4.40 MB` (`f667d6db5e728e73...`) |
| `data/text_t09/colab_imported/llm_round_c/winner_full_dev_r0.jsonl` | `Qwen/Qwen3-8B-AWQ` (`4da05a8edb55...`) | `R0_NONE` | `1,494 / 1,494` | **`98.73%`** | `4.39 MB` (`b03ef0fab760d823...`) |
| `data/text_t09/colab_imported/llm_round_c/qwen3_4b_full_dev_r5.jsonl` | `Qwen/Qwen3-4B-Instruct-2507` (`cdbee75f17c0...`) | `R5_HYBRID` | `1,494 / 1,494` | **`94.65%`** | `4.70 MB` (`e032fb4b1ec9a2f6...`) |
| `data/text_t09/colab_imported/embeddings/{qwen3_emb_0.6b,bge_m3}/...` | `Qwen3-Embedding-0.6B` + `BAAI/bge-m3` | `title/body/title_body` | `1,494 × 3 × 2` | `100.00%` | 6 套 `embeddings.npy` (`1024d`) |

**当前剩余额度**：**`52.72 CU`**（全部 GPU 实例已彻底停止，`Usage rate: 0.00/hr`），为后续确认期研究或新研究方向（如财务附注/业绩说明会问答/研报深度抽取）保留了充裕算力储备。
