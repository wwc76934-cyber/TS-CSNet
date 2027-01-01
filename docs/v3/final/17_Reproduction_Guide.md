# TS-T13-I：TS-CSNet V3.0 全项目一键复现手册（Reproduction Guide）

> **适用版本**：TS-CSNet V3.0 Final Release（分支 `ts/v3-t13-final-validation-and-release`）  
> **硬件与算力需求**：纯本地 CPU（推荐 8 核 / 16 GB 内存，Windows PowerShell 5.1+ 或 Linux/macOS Python 3.10+），**`0.00 CU` 云端 GPU**（历史 TS-T08/T09/T10/T11 的 Colab 语义资产均已离线固化于本地磁盘，无需重新启动 GPU 即可复现全部 TS-T13 审计、确认、归因与报告生成）。

---

## 1. 环境与依赖核验

```powershell
# 1. 检出项目分支并核验 Python 关键依赖
git checkout ts/v3-t13-final-validation-and-release
python -B -c "import numpy, pandas, scipy, torch, matplotlib, pypdf, fitz; print('Core environment OK')"

# 2. 运行全历史 + TS-T13 自动化回归测试套件（约 60 秒，须 100% PASS）
python -B -m unittest tests\test_v3_t07.py tests\test_v3_t09.py tests\test_v3_t10.py tests\test_v3_t11.py tests\test_v3_t12.py tests\test_v3_t13.py -v
```

> **数据根目录说明**：[`tscs_alpha/v3/paths.py`](../../../tscs_alpha/v3/paths.py) 支持自动解析当前仓库目录或环境变量 `TSCS_MAIN_REPO`（默认 `D:\QuantProjects\tscs-alpha`）中的只读底层历史行情缓存（`data/v2_extended/`、`outputs/v2_research/`、`data/text_t07/`、`data/text_t09/`），因此在干净 git worktree 中亦可零拷贝直接复现。

---

## 2. 分阶段端到端复现命令（TS-T13-A 至 TS-T13-K）

### 阶段一：全链路独立审计与 P2 纯 PIT 重建（TS-T13-A & B）

```powershell
# A1 数据血缘 + A2 2021 折 3 种子 CPU 现场重训 + A3 组合约束 + A4 四种执行真实性审计（约 13 分钟）
python -B -u scripts\v3_t13_01_independent_audit.py

# B1-B3 独立纯 PIT P2 生产器构建与 L0-L10 DEV 逐层核对（约 6 分钟）
python -B -u scripts\v3_t13_02_p2_reconstruction_and_repro.py
```

### 阶段二：物理分区隔离、2022–2025 元数据审计与 DEV 实战彩排（TS-T13-C & D）

```powershell
# C2-C3 构建物理隔离目录 data/t13_isolated/{dev, confirm, observed_2026, forward} 并执行零收益元数据审计（约 20 秒）
python -B scripts\v3_t13_03_partition_and_prepare_data.py

# D 校验冻结预注册 Manifest 全部 13 项文件 SHA-256 指纹与分区边界
python -B scripts\v3_t13_confirm_runner.py --mode validate_manifest
python -B scripts\v3_t13_confirm_runner.py --mode audit

# 校验已落盘 DEV 彩排归档不可变哈希（11/11 文件）
python -B scripts\v3_t13_confirm_runner.py --mode verify_archive --archive-dir outputs\v3_research\t13\dry_run_dev\dry_run_dev_2016_2021
```

### 阶段三：校验一次性 2022–2025 正式确认不可变归档（TS-T13-E）

> **治理提示**：`confirm_2022_2025_oneshot_v1` 已完成并永久锁定；直接再次以相同 `--run-id` 调用 `--mode execute_confirm` 将被 `DuplicateConfirmRunError` 自动拦截。复现校验应使用只读 `--mode verify_archive` 与 `--mode generate_report`：

```powershell
# 加密校验确认期全部归档文件 SHA-256 无篡改
python -B scripts\v3_t13_confirm_runner.py --mode verify_archive --archive-dir outputs\v3_research\t13\confirm_runs\confirm_2022_2025_oneshot_v1

# 从已校验归档重新生成标准确认摘要
python -B scripts\v3_t13_confirm_runner.py --mode generate_report --archive-dir outputs\v3_research\t13\confirm_runs\confirm_2022_2025_oneshot_v1
```

### 阶段四：全历史跨期评估、归因、容量、2026 补充复核与 R1–R12 综合验收（TS-T13-F）

```powershell
python -B -u scripts\v3_t13_05_full_evaluation_and_attribution.py
```

### 阶段五：前瞻模拟交易系统校验与离线演练（TS-T13-H）

```powershell
# 核查实时账户完整性（S0 / S1 / S2 / FINAL_V3）与数据就绪状态
python -B scripts\v3_t13_paper_trading_cli.py update_data
python -B scripts\v3_t13_paper_trading_cli.py verify_account --strategy-id ALL

# 运行独立隔离离线边界演练（含 live PyTorch 三种子推理、跌停锁仓、停牌、分红现金、幂等性校验）
python -B scripts\v3_t13_paper_trading_cli.py run_rehearsal
```

### 阶段六：高清中文图表、最终研究报告 PDF 与 Markdown 链接审计（TS-T13-J）

```powershell
# 生成全部 300-DPI 高清中文发表级图表（outputs/v3_research/t13/figures/）
python -B scripts\v3_t13_06_generate_figures.py

# 构建最终中文研究报告 PDF 与 2-4 页管理层摘要 PDF（使用 Edge Headless 渲染）
python -B scripts\v3_t13_07_build_pdfs.py

# 自动校验 docs/v3/final/ 下全部 Markdown 相对链接零断链、零 file:/// 本地绝对路径
python -B -c "import re, pathlib, sys; root=pathlib.Path('docs/v3/final'); issues=[]; files=sorted(root.glob('*.md')); [issues.append((str(p), m)) for p in files for m in re.findall(r'\[[^\]]*\]\(([^)]+)\)', p.read_text(encoding='utf-8')) if m.startswith('file:') or (not m.startswith(('http://','https://','#')) and not (p.parent / m.split('#')[0]).resolve().exists())]; print('Checked', len(files), 'docs; Issues:', issues); sys.exit(1 if issues else 0)"
```

---

## 3. 核心产物目录速查

| 目录 / 文件 | 核心内容 |
|---|---|
| `docs/v3/final/01..18_*.md` | TS-T13 全套 18 篇分报告、操作手册、复盘、面试题库与简历素材 |
| `docs/v3/final/TS_CSNet_V3_Final_Research_Report.{md,pdf}` | TS-CSNet V3.0 完整 20 章中文研究总报告（Markdown + 排版 PDF） |
| `docs/v3/final/TS_CSNet_V3_Executive_Summary.pdf` | 2–4 页管理层/面试精简摘要 PDF |
| `outputs/v3_research/t13/confirm_runs/confirm_2022_2025_oneshot_v1/` | 2022–2025 一次性确认不可变归档（含 `archive_sha256_manifest.json`） |
| `outputs/v3_research/t13/final_eval/` | F1–F6 全历史指标、归因、容量、2026 补充复核与 R1–R12 验收 JSON/CSV |
| `outputs/v3_research/t13/figures/` | 全部真实数据中文发表级图表（PNG 300 DPI） |
| `outputs/paper_trading/v3_final_forward/` | 四套隔离前瞻模拟交易账户（`FORWARD_READY_AWAITING_NEW_MARKET_DATA`） |
