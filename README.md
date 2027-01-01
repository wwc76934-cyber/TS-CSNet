# TS-CSNet V3.0：中证 500 指数增强量化研究、金融大模型实证与前瞻模拟交易系统

[![Python 3.12](https://img.shields.io/badge/Python-3.12-blue.svg)](#) [![PyTorch CPU](https://img.shields.io/badge/PyTorch-CPU%20Reproducible-orange.svg)](#) [![Unit Tests](https://img.shields.io/badge/Regression%20Tests-57%2F57%20Passed-brightgreen.svg)](#) [![Governance](https://img.shields.io/badge/Confirm%20Verdict-NOT__CONFIRMED%20%E2%86%92%20S1%20Frozen-informational.svg)](#)

**TS-CSNet V3.0** 是一套具备专业买方量化研究标准、严格防过拟合治理、完整代码可复现性与真实经济价值评估的**中证 500 指数增强研究系统**。项目历经 **V1.0 筑基 -> V2.0 残差升级 -> V3.0（TS-T06 至 TS-T13）** 全周期演进，系统回答了两大核心问题：

1. **量化组合转化效率**：如何在严格控制换手、交易成本、行业与 Beta 暴露的前提下，将自建轻量时序-截面排序网络 `TS-CSNet`（14,977 参）的选股排序能力转化为稳健的扣费后净超额；
2. **金融文本与大语言模型真实增量**：在控制强结构化特征与真实组合约束后，现代 Embedding（`BGE-M3`、`Qwen3-Embedding-0.6B`）、生成式大模型（`Qwen3-4B/8B-AWQ`）以及确定性公告风险规则能否在样本外改善实际指数增强策略。

> **最终 V3.0 正式冻结主策略**：**`S1_B0_Prime_T09_FixedProj`**（在 `2022–2025` 一次性物理封存确认中，唯一文本风控候选 `P2` 录得 `-3.91 bps/yr, NW t = -0.112`，严格按预注册协议裁定 **`NOT_CONFIRMED`** 并无条件回退冻结纯量化基线 `S1`，绝不事后调参粉饰。）

---

## 核心交付文档直达

| 文档类型 | 路径 | 核心内容 |
|---|---|---|
| **中文总报告（20 章完整版）** | [`TS_CSNet_V3_Final_Research_Report.md`](docs/v3/final/TS_CSNet_V3_Final_Research_Report.md) / [PDF](docs/v3/final/TS_CSNet_V3_Final_Research_Report.pdf) | 全周期方法论、独立审计、确认实验、归因容量、LLM 终篇与前瞻系统完整汇编（含 16 张高清图） |
| **执行摘要（2–4 页精简版）** | [`TS_CSNet_V3_Executive_Summary.md`](docs/v3/final/TS_CSNet_V3_Executive_Summary.md) / [PDF](docs/v3/final/TS_CSNet_V3_Executive_Summary.pdf) | 核心结论、指标总表、确认裁决与 R1–R12 五层成熟度一览 |
| **全链路独立审计（A1–A4 & B）** | [`01_Project_Independent_Audit.md`](docs/v3/final/01_Project_Independent_Audit.md)（分报告 [`02`](docs/v3/final/02_Data_Lineage_and_PIT_Audit.md) / [`03`](docs/v3/final/03_Model_and_Training_Audit.md) / [`04`](docs/v3/final/04_Backtest_and_Execution_Audit.md) / [`05`](docs/v3/final/05_P2_Independent_Reconstruction.md)） | 数据血缘、2021 折 CPU 比特级重训复现、约束与 4 模式执行真实性审计、独立纯 PIT P2 重建 |
| **预注册与一次性确认实验** | [`06_Final_Preregistered_Protocol.md`](docs/v3/final/06_Final_Preregistered_Protocol.md) / [`07_Confirmation_Readiness.md`](docs/v3/final/07_Confirmation_Readiness.md) / [`08_One_Shot_Confirmation_Report.md`](docs/v3/final/08_One_Shot_Confirmation_Report.md) | 启封前冻结协议与 13/13 SHA-256 指纹、2022–2025 一次性盲验与 340 组安慰剂完整归档 |
| **归因、容量、LLM 终篇与验收** | [`09_Final_Performance_and_Attribution.md`](docs/v3/final/09_Final_Performance_and_Attribution.md) / [`10_Robustness_and_Capacity.md`](docs/v3/final/10_Robustness_and_Capacity.md) / [`11_Financial_Text_Research_Conclusion.md`](docs/v3/final/11_Financial_Text_Research_Conclusion.md) / [`13_Final_Acceptance_Report.md`](docs/v3/final/13_Final_Acceptance_Report.md) | Brinson/风格/P2 法医归因、1M–100M 容量曲线、六大文本赛道总评、R1–R12 & Q1–Q15 裁决 |
| **前瞻模拟、复现与局限手册** | [`12_Forward_Paper_Trading_Guide.md`](docs/v3/final/12_Forward_Paper_Trading_Guide.md) / [`17_Reproduction_Guide.md`](docs/v3/final/17_Reproduction_Guide.md) / [`18_Known_Limitations.md`](docs/v3/final/18_Known_Limitations.md) / [`Release_Notes_V3.0.md`](docs/v3/final/Release_Notes_V3.0.md) | 四账户哈希链模拟交易 CLI、一键复现指令、15 项诚实局限清单与 V3.0 发布说明 |
| **复盘、面试题库与简历素材** | [`14_Project_Review_and_Learning.md`](docs/v3/final/14_Project_Review_and_Learning.md) / [`15_Interview_Questions_and_Answers.md`](docs/v3/final/15_Interview_Questions_and_Answers.md) / [`16_Resume_Materials.md`](docs/v3/final/16_Resume_Materials.md) | 五次演进跃迁、42 道高频量化/AI 深度面试问答与 4 档演讲稿、4 赛道简历素材 |

---

## 1. 全周期核心业绩总览（基准：中证 500 全收益 `H00905`）

| 评估区间（样本治理性质） | 策略 ID | 年化净超额 | 信息比率 IR | 跟踪误差 TE | 事后 Beta | CAPM 纯 Alpha | 相对最大回撤 | 主动 CVaR 5% | 年化单边换手 | 年度胜率 |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `2013–2025` *(13 年全历史)* | `S0_Frozen_V2` | +4.997% | 1.0607 | 4.44% | 0.9553 | +5.186% | -10.48% | -0.613% | 6.483x | 12/13 |
| **`2013–2025`** *(13 年全历史)* | **`S1_B0_Prime` (V3.0 冻结)** | **+4.892%** | **1.0437** | **4.40%** | **0.9529** | **+5.094%** | **-9.58%** | **-0.594%** | **4.236x** | **12/13** |
| `2016–2025` *(10 年可比)* | `S0_Frozen_V2` | +3.586% | 0.7425 | 4.46% | 0.9341 | +3.644% | -10.23% | -0.635% | 6.307x | 9/10 |
| **`2016–2025`** *(10 年可比)* | **`S1_B0_Prime` (V3.0 冻结)** | **+3.723%** | **0.7692** | 4.57% | **0.9471** | **+3.778%** | **-9.42%** | **-0.632%** | **4.371x** | **9/10** |
| `2022–2025` *(量化复用)* | `S0_Frozen_V2` | +0.220% | -0.0396 | 4.84% | 0.8836 | +0.320% | -10.23% | -0.707% | 6.141x | 3/4 |
| **`2022–2025`** *(量化复用)* | **`S1_B0_Prime` (V3.0 冻结)** | **+1.144%** | **+0.1849** | **4.71%** | **0.9167** | **+1.237%** | **-9.42%** | **-0.619%** | **4.535x** | **3/4** |
| `2022–2025` *(P2 首次盲验)* | `S2_P2_Title_Rules_HardExcl` | +1.104% | +0.1825 | 4.70% | 0.9223 | +1.198% | -9.34% | -0.617% | 4.608x | 3/4 |
| `2026-01..12-08` *(补充非确认)* | `S1_B0_Prime` (`S0` Beta 0.62) | +3.120% | +0.2398 | 8.65% | 0.8460 | -0.604% | -12.14% | -1.217% | 4.541x | 1/1 |

![TS-CSNet V3.0 端到端架构与演进路线](outputs/v3_research/t13/figures/fig01_architecture_and_timeline.png)
![2022–2025 一次性正式确认实验净值与回撤](outputs/v3_research/t13/figures/fig05_confirm_2022_2025_nav_and_dd.png)

---

## 2. 四大核心研究与工程贡献

1. **高可信度量化基线重构与精准可复现**：克服 V1 `ListNet` 波动率陷阱，升级残差标签与 `B0_Prime` 四重理论约束（`EMA 0.30` + `Hysteresis 65/35` + `20% NTR` + `Hard Beta QP`），单边换手降 `-34.7%`；CPU 现场重训 2021 折 3 种子 `TSCSNet` 与缓存 26,000 个预测达成 `max_abs_diff = 0.000000`（`MODEL_REPRODUCIBLE_EXACT`）；1,000 万–5,000 万 RMB 容量下均值 ADV 占比 `< 0.06%`。
2. **多源 PIT 金融文本与 LLM 严格实证**：横跨业绩预告（9.7 万条）、风险公告 PDF（1,494 篇）、年报 MD&A（2,794 对）与深交所机构调研（4,637 条）完成 `Qwen3-4B/8B-AWQ`、`BGE-M3` 与 `Qwen3-Embedding` 对照实验，落地零无操作反污染/反事实审计，并用 `L0–L13` 传导分解与 MDE 框架科学解释“为何事件/基本面层显著的 LLM 信号在长仓指增中未能转化为可交易净超额”。
3. **一次性封存确认实验与科研诚信典范**：建立物理隔离分区与 CLI 双重令牌封存确认框架，完成含 8 组敏感性与 340 组匹配安慰剂的 `confirm_2022_2025_oneshot_v1`（11/11 文件 SHA-256 不可变封印）；面对 `P2` 确认期 `-3.91 bps`（`NOT_CONFIRMED`），严格拒绝事后调参并给出法医级事件归因，无条件回退冻结 `S1`。
4. **防篡改前瞻模拟交易系统与回归护城河**：构建四账户同步管理的 `V3ForwardPaperAccount`（实时 3 种子 PyTorch 推理、只追加 SHA-256 哈希承诺链、幂等撮合、A 股 T+1/跌停/停牌/分红现金与历史回填硬拦截），全仓库累计 **57/57 自动化单元测试通过**。

---

## 3. 快速验证与一键复现命令

```powershell
# 1. 运行全历史 + V3.0 自动化回归测试（57/57 PASS，约 60 秒）
python -B -m unittest tests\test_v3_t07.py tests\test_v3_t09.py tests\test_v3_t10.py tests\test_v3_t11.py tests\test_v3_t12.py tests\test_v3_t13.py -v

# 2. 加密校验 2022–2025 一次性正式确认不可变归档（11/11 SHA-256 verified）
python -B scripts\v3_t13_confirm_runner.py --mode verify_archive --archive-dir outputs\v3_research\t13\confirm_runs\confirm_2022_2025_oneshot_v1

# 3. 核查前瞻模拟交易实时账户完整性（S0 / S1 / S2 / FINAL_V3）并运行离线全边界演练
python -B scripts\v3_t13_paper_trading_cli.py update_data
python -B scripts\v3_t13_paper_trading_cli.py verify_account --strategy-id ALL
python -B scripts\v3_t13_paper_trading_cli.py run_rehearsal
```

完整端到端复现步骤详见 [`docs/v3/final/17_Reproduction_Guide.md`](docs/v3/final/17_Reproduction_Guide.md)；项目历史 V1.0 课程中期资料保留于 `docs/MIDTERM_PROGRESS_REPORT.md`。
