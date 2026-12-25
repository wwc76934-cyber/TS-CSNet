# TS-CSNet V3.0 — TS-T07-E：金融事件数据中台建设与质量评测报告

> **对应任务**：`TS-T07-E`（E1–E7）  
> **核心代码库**：[eastmoney.py](file:///C:/Users/18137/.gemini/antigravity/worktrees/tscs-alpha/ts_t07_baseline_and/tscs_alpha/v3/text_data/eastmoney.py)、[cninfo_v2.py](file:///C:/Users/18137/.gemini/antigravity/worktrees/tscs-alpha/ts_t07_baseline_and/tscs_alpha/v3/text_data/cninfo_v2.py)、[versioning.py](file:///C:/Users/18137/.gemini/antigravity/worktrees/tscs-alpha/ts_t07_baseline_and/tscs_alpha/v3/text_data/versioning.py)、[pit.py](file:///C:/Users/18137/.gemini/antigravity/worktrees/tscs-alpha/ts_t07_baseline_and/tscs_alpha/v3/text_data/pit.py)、[pit_store.py](file:///C:/Users/18137/.gemini/antigravity/worktrees/tscs-alpha/ts_t07_baseline_and/tscs_alpha/v3/text_data/pit_store.py)  
> **运行入口**：[v3_t07_01_collect_eastmoney_full.py](file:///C:/Users/18137/.gemini/antigravity/worktrees/tscs-alpha/ts_t07_baseline_and/scripts/v3_t07_01_collect_eastmoney_full.py)、[v3_t07_02_collect_cninfo_p0.py](file:///C:/Users/18137/.gemini/antigravity/worktrees/tscs-alpha/ts_t07_baseline_and/scripts/v3_t07_02_collect_cninfo_p0.py)、[v3_t07_07_version_chains_pdf_and_h3.py](file:///C:/Users/18137/.gemini/antigravity/worktrees/tscs-alpha/ts_t07_baseline_and/scripts/v3_t07_07_version_chains_pdf_and_h3.py)  
> **本地数据目录（Git 忽略）**：`data/text_t07/{raw,normalized,event,feature,colab_upload}`

---

## 1. 首批全量真实金融文本资产总览（E1–E3）

严格以中证 500 **历史动态全成分股池**为边界（2010–2026 共 **1,710 只**历史成分股，含已调出/退市公司，彻底杜绝生存者偏差；其中巨潮 `orgId` 解析成功率 `1,710 / 1,710 = 100.0%`，SH 885 只、SZ 825 只、缺失 0 只），本阶段完成了全部 P0 数据源的完整、断点可续、SHA-256 校验采集，共落盘 **`223,931` 条**真实结构化业绩预告与官方公告索引记录，且将 `2010–2025` 与 `2026` 物理分表隔离：

| 数据源与类别 | 覆盖范围 | 2010–2025 历史分区 | 2026 独立分区 | 总计记录数 | 覆盖股票数 | 分片完整率 | 采集失败分片 | 备注 |
|---|---|---:|---:|---:|---:|---:|---:|---|
| 东方财富业绩预告 `004`（归母净利） | 全市场（含全部 1,710 池内股） | 92,103 | 5,368 | **97,471** | 全 A（池内 36,321 条） | 68 / 68 (100%) | 0 | 4 键确定性排序 + 自动子分片，0 重复、0 漏采 |
| 东方财富业绩预告 `005`（扣非净利） | 全市场 | 30,889 | 5,229 | **36,118** | 全 A | 68 / 68 (100%) | 0 | 支持扣非 vs 归母增长质量交叉验证 |
| 巨潮 `yjyg`（业绩预告/修正/快报） | 全部 1,710 中证 500 历史股 | 37,589 | 2,015 | **39,604** | 1,692 | 172 / 172 (100%) | 0 | 10 股同交易所精确批采（单股核验 100% 一致） |
| 巨潮 `fxts`（重大风险提示） | 全部 1,710 中证 500 历史股 | 26,747 | 2,223 | **28,970** | 1,656 | 172 / 172 (100%) | 0 | H3 风险事件核心底座 |
| 巨潮 `bcgz`（补充更正） | 全部 1,710 中证 500 历史股 | 15,513 | 229 | **15,742** | 1,582 | 172 / 172 (100%) | 0 | 支撑 A4 补丁与修正版本链 |
| 巨潮 `cqdq`（澄清致歉） | 全部 1,710 中证 500 历史股 | 2,598 | 24 | **2,622** | 1,076 | 172 / 172 (100%) | 0 | 舆论澄清与重大事件核实 |
| 巨潮 `tbclts`（特别处理与退市） | 全部 1,710 中证 500 历史股 | 3,164 | 240 | **3,404** | 466 | 172 / 172 (100%) | 0 | ST/*ST/退市风险核心负向样本 |
| **合计（P0 全量资产）** | **2010–2026（物理隔离 2026）** | **208,603** | **15,328** | **223,931** | **1,710 历史全池** | **996 / 996 (100%)** | **0** | 全部携带不可变原始分片与 SHA-256 清单 |

> [!NOTE]
> **P1 / P2 范围说明**：按 E2 优先级约束，本阶段集中完成全部 P0 资产的 100% 高质量建库；P1（重大合同/中标、产能、投资者关系活动记录、年报 MD&A）因巨潮“日常经营”类别在 T06 实测中混杂大量非核心杂项且单类体量超数十万份 PDF，已留作 TS-T08 专题（先做标题精准分类器再定向下载 PDF）；P2 财经新闻/舆情不阻塞当前主线。

### 1.1 巨潮 P0 年度覆盖分布（2010–2025）

（数据源：[e5_cninfo_p0_yearly_coverage_2010_2025.csv](file:///C:/Users/18137/.gemini/antigravity/worktrees/tscs-alpha/ts_t07_baseline_and/outputs/v3_research/t07/text_data/e5_cninfo_p0_yearly_coverage_2010_2025.csv)）

| 年份 | `yjyg` | `fxts` | `bcgz` | `cqdq` | `tbclts` | 东财 `004` 全市场 | 东财 `004` 池内 | 东财 `change_reason` 非空率 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 2010 | 1,636 | 468 | 365 | 176 | 205 | 2,418 | 1,305 | 6.04% |
| 2011 | 1,811 | 369 | 445 | 194 | 199 | 3,652 | 1,868 | 6.63% |
| 2012 | 2,121 | 470 | 575 | 211 | 197 | 5,087 | 2,250 | 5.33% |
| 2013 | 2,274 | 784 | 906 | 267 | 169 | 5,305 | 2,317 | **98.34%** |
| 2014 | 2,190 | 1,063 | 1,381 | 250 | 124 | 5,554 | 2,356 | 97.08% |
| 2015 | 2,347 | 3,467 | 1,748 | 184 | 98 | 6,178 | 2,502 | 96.70% |
| 2016 | 2,476 | 1,204 | 1,879 | 220 | 43 | 6,786 | 2,634 | 97.76% |
| 2017 | 2,672 | 1,115 | 1,642 | 217 | 86 | 7,770 | 2,845 | 96.72% |
| 2018 | 2,755 | 1,371 | 1,543 | 186 | 196 | 7,928 | 2,712 | 98.61% |
| 2019 | 2,743 | 1,952 | 1,100 | 148 | 184 | 6,693 | 2,158 | 97.85% |
| 2020 | 2,766 | 2,746 | 879 | 105 | 244 | 6,650 | 2,189 | 96.12% |
| 2021 | 3,044 | 2,901 | 835 | 101 | 222 | 6,929 | 2,381 | 94.57% |
| 2022 | 2,566 | 2,150 | 815 | 132 | 365 | 5,791 | 1,909 | 94.39% |
| 2023 | 2,237 | 1,724 | 666 | 110 | 282 | 5,338 | 1,719 | 95.56% |
| 2024 | 2,065 | 2,723 | 461 | 80 | 259 | 5,058 | 1,616 | 98.36% |
| 2025 | 1,886 | 2,240 | 273 | 17 | 291 | 4,966 | 1,534 | 97.89% |

**关键覆盖特征**：
- 2010–2012 巨潮公告索引与 PDF 均完整可用（可用于历史预热），但东方财富结构化 `change_reason` 摘要在 2010–2012 填充率仅 `5%–7%`，自 **2013 年起跃升至 `94.4%–98.6%`**，与 DEV 起始年（2013）完美契合。
- 巨潮 5 类公告的 `reported_sum`（`90,526`）略高于唯一 `document_id` 总数（`90,342`，差 184 条即 `0.20%`），原因在于多股联合公告/跨页重复 ID 经 `document_id` 精确去重，全部 860/860 分片均通过完整性校验且 0 分片触发 1,500 条分页截断上限（`bisected_shards = 0`）。

---

## 2. 分层架构与文档/事件身份模型（E4–E5）

本地中台采用轻量、零外部数据库运维成本的 **Parquet + JSONL 不可变分层存储**（不引入复杂分布式服务）：

```text
data/text_t07/
├── raw/                         # 不可变原始层：API 原始分片、原始 PDF、manifest_*.json、failed_*.jsonl
│   ├── eastmoney/               # 68+68 分片 + SHA-256 清单
│   └── cninfo_v2/               # 860 JSONL 分片 + 195 份真实 PDF + org_id_map.json
├── normalized/                  # 标准化层：统一 security_id / published_at / report_period / 去重（<=2025 与 2026 隔离）
│   ├── eastmoney_forecasts_{004,005}_{2010_2025,2026}.parquet
│   ├── cninfo_{yjyg,fxts,bcgz,cqdq,tbclts}_{2010_2025,2026}.parquet
│   └── cninfo_pdf_text/<code6>/<ann_id>.txt
├── event/                       # 事件与版本链层：区分 document_id 与 event_id，挂载 parent_version_id 与 available_at
│   └── forecast_version_chains_2010_2025.parquet   (52,973 rows)
├── feature/                     # 特征与语义资产层：结构化/词典/Embedding/LLM 抽取（携带 content_hash 溯源）
│   └── text_features_2010_2025.parquet             (92,103 rows)
└── colab_upload/                # 纯公开文本 Colab 执行包（53.3 MB + SHA256SUMS.txt）
```

### 2.1 文档与事件身份解耦

严格遵守“**禁止将一份文档简单等同于一个独立投资信号**”：
- **文档级主键**：`document_id`（如 `cninfo:<announcementId>` 或 `em:<code6>:<report_period>:<indicator>:<notice_date>`），伴随 `source_url`、`published_at`、`published_precision`、`fetched_at`、`content_hash`、`parser_version`。
- **经济事件级主键**：`event_id`（如 `evt:<security_id>:forecast:<report_period>`），同一经济事件按 `(published_at, document_id)` 构建 `version_id = 1, 2, ...` 与 `parent_version_id` 版本链，在 `available_at` 与 `first_tradable_at` 三时钟约束下，任何历史查询时点只返回**彼时可见的最新版本**，避免重复计数。

### 2.2 全池业绩预告版本链统计（E5 & A4）

在全池 2010–2025 `yjyg + bcgz`（`52,973` 份公告）中，识别出业绩预告族文档并成功解析 `report_period` 的比例达 **`86.37%`**：
- `FINAL_ONLY`（仅单一最终版）：`24,016`
- `ORIGINAL`（存在后续修订的原始根版本）：`979`
- `REVISION_1` / `REVISION_2` / `REVISION_3+`：`799` / `110` / `34`
- `CORRECTION_1` / `CORRECTION_2+`（补充更正）：`230` / `19`
- `ORIGINAL_MISSING`（独立修正未见独立原预告，含 `28` 份正文确认为定期报告内嵌）：`1,642`
- `CANCELLED` / `CANCELLED_NO_PARENT`：`24`；`UNMATCHED`（未解析报告期）：`183`。

---

## 3. PDF 解析选型与分层抽样质量评测（E6）

针对巨潮 A 股公告以原生矢量中文文本 PDF 为主的特征，本阶段选用轻量高效的 **PyMuPDF (`pymupdf 2.1`)** 进行解析（无需对普通文本 PDF 调用昂贵视觉大模型/Docling/MinerU；对未来可能遇到的纯扫描件保留 OCR 降级分支）。

我们在 `2010–2014`（早期版式）、`2015–2019`（中期）、`2020–2025`（现代版式）及 4 个核心类别（`yjyg` 原版与修正、`fxts`、`tbclts`、`bcgz`）中分层随机抽样 **195 份真实 PDF** 开展端到端下载、Magic Bytes 核验与结构化质检（数据源自 [e6_pdf_quality_summary.json](file:///C:/Users/18137/.gemini/antigravity/worktrees/tscs-alpha/ts_t07_baseline_and/outputs/v3_research/t07/text_data/e6_pdf_quality_summary.json) 与 [e6_pdf_quality_audit.csv](file:///C:/Users/18137/.gemini/antigravity/worktrees/tscs-alpha/ts_t07_baseline_and/outputs/v3_research/t07/text_data/e6_pdf_quality_audit.csv)）：

| 质检维度 | 实测结果（195 份真实 PDF） | 说明 |
|---|---:|---|
| 有效 PDF 下载率（`%PDF-` 魔数核验） | **195 / 195 (100.0%)** | 0 份 HTML 错页或截断文件 |
| PyMuPDF 解析成功率 | **195 / 195 (100.0%)** | 跨 2010–2025 三个年代均为 100.0% |
| 空文本率（`< 30` 字符） | **0.0%** | 195 份中未发现纯图像扫描无文本件 |
| 平均乱码字符率（替换符/控制符占比） | **0.0113%**（`1.13e-4`） | 文本干净度极高 |
| 前 2 页证券代码精确核验率 | **99.49%（194 / 195）** | 股票映射错误率 `< 0.52%` |
| `yjyg` 关键章节“业绩变动原因”正则检出率 | **67.5%**（120 份 `yjyg`） | 其余 32.5% 为业绩快报或非常规标题格式（直接用全文即可保留完整信息） |
| `yjyg` 提及非经常性损益比例 | **42.5%** | 验证 H1 区分主营与非经常性因素的必要性 |

### 分年代与分类别稳定性

| 分组 | 样本数 | 解析成功率 | 中位字符数 | 中位页数 |
|---|---:|---:|---:|---:|
| `2010–2014`（早期版式） | 80 | 100.0% | 818.5 | 2.0 |
| `2015–2019`（中期版式） | 64 | 100.0% | 947.5 | 2.0 |
| `2020–2025`（现代版式） | 51 | 100.0% | 1,209.0 | 2.0 |
| `yjyg` / `fxts` / `tbclts` / `bcgz` | 120 / 35 / 20 / 20 | 均为 100.0% | 870 / 1,167 / 1,402 / 842 | — |

> [!NOTE]
> 以上评测指标为基于规则的自动化质量核验（明确标注为自动核验，未虚构人工金标准）。在 195 份样本中，现代公告信息量较早期增长约 48%（`818 -> 1,209` 字），PyMuPDF 在全部年代均无需昂贵 VLM 即可达到 `100%` 可用率。

---

## 4. 独立 PIT 查询接口与 10 大不变量验证（E7）

[PITTextEventStore](file:///C:/Users/18137/.gemini/antigravity/worktrees/tscs-alpha/ts_t07_baseline_and/tscs_alpha/v3/text_data/pit_store.py) 作为完全独立于 TS-CSNet V2 神经网络的轻量库实现（可供未来 QuantEvo 等系统直接复用），提供 5 个标准 PIT 接口：
- `PITTextEventStore.from_data_dir(data_root, trading_days, include_2026_partition=False)`（默认物理隔离 2026 分区）
- `get_documents_asof(asof_ts, security_ids, categories, pipeline_mode)`
- `get_events_asof(asof_ts, security_ids, document_families, deduplicate_by_event=True)`
- `get_latest_forecast_asof(asof_ts, security_id, report_period, indicator_code="004")`
- `get_forecast_revision_history(security_id, report_period, asof_ts)`
- `get_text_features_asof(asof_ts, security_ids, lookback_calendar_days)`

### 4.1 真实持久化库实时核验与 10 大不变量清单

在全量落盘 Parquet 库上执行实时加载查询核验（[e7_pit_store_live_verification.json](file:///C:/Users/18137/.gemini/antigravity/worktrees/tscs-alpha/ts_t07_baseline_and/outputs/v3_research/t07/text_data/e7_pit_store_live_verification.json)）：
- 实时加载规模：`documents = 85,611`、`events = 52,973`、`forecasts = 122,992`、`features = 92,103`；
- 历史切片查询（`asof = 2018-06-30`）：`post_asof_leakage_count = 0`，`passed = true`；
- 全部 10 项 E7 PIT 不变量（未来追加不变性、未来修正不覆写原版、缺失原版显式标示、盘后不进入当日信号、非交易日正确对齐、重复公告不重复计数、缺失文本 vs 中性文本严格区分、无公告 vs 采集失败严格区分、历史改名不误映射、派生特征 100% 携带 `document_id + event_id + content_hash` 溯源）均已在 [test_v3_t07.py](file:///C:/Users/18137/.gemini/antigravity/worktrees/tscs-alpha/ts_t07_baseline_and/tests/test_v3_t07.py) (`test_05`, `test_06`, `test_07`) 中通过自动化单元测试验证。
