# TS-T13-D：一次性确认实验就绪验收清单（Confirmation Readiness Checklist）

> **就绪总状态**：**`READY_FOR_CONFIRMATION`**（严格等待项目负责人书面启封授权；**`2022–2025 TEXT_CONFIRM` 当前仍处于物理与代码双重封存状态**）  
> **基准提交（Commit 3）**：`5482af98218732f6946bcc838e631fd049c5b260`（分支 `ts/v3-t13-final-validation-and-release`）  
> **冻结协议与 Manifest**：[`06_Final_Preregistered_Protocol.md`](06_Final_Preregistered_Protocol.md) | [`t13_final_manifest.json`](../../../outputs/v3_research/t13/preregistration/t13_final_manifest.json)  
> **本阶段 GPU 消耗**：**`0.00 CU`**（纯本地 CPU，零 Colab 调用）

---

## 1. 十一项强制确认前准入门槛逐项验收

| 序号 | 准入门槛 | 验收结果 | 实证依据与可复核产物 |
|---:|---|---|---|
| **1** | **全链路独立审计闭环（A1–A4）** | **PASS（含透明披露）** | 完成 [`01_Project_Independent_Audit.md`](01_Project_Independent_Audit.md)、[`02_Data_Lineage_and_PIT_Audit.md`](02_Data_Lineage_and_PIT_Audit.md)、[`03_Model_and_Training_Audit.md`](03_Model_and_Training_Audit.md)、[`04_Backtest_and_Execution_Audit.md`](04_Backtest_and_Execution_Audit.md)：1,681 只历史成分股零幸存者偏差、PIT 申万行业含 2,019 个生效日与 910 只切换股、13 折严格 `<` Purge Gap 零违规、2021 折现场重训 `max_abs_diff = 0.000000`（`MODEL_REPRODUCIBLE_EXACT`）、资金守恒误差 `< 1.89e-12`、`open[d]` NTR 检查无前视夸大（`ClosePrevW` 反增 `+0.92bp`）。 |
| **2** | **独立纯 PIT P2 生产器上线（TS-T13-B）** | **PASS** | [`p2_producer.py`](../../../tscs_alpha/v3/risk_portfolio/p2_producer.py)（`p2_standalone_pure_pit_v1.0`）直接从巨潮原始 4 类公告生产全量事件，彻底解除对 T08 收益事件表及 `k_pos`/`open[t0]>0` 预过滤依赖；L0–L10 逐层核对偏差 `0.00000000`，解决 `1,142 vs 1,136` 末期跨年调仓差异，并找回 11 条新调入成分股风险事件（详见 [`05_P2_Independent_Reconstruction.md`](05_P2_Independent_Reconstruction.md)）。 |
| **3** | **样本物理隔离与白名单强制校验（C2）** | **PASS** | [`v3_t13_03_partition_and_prepare_data.py`](../../../scripts/v3_t13_03_partition_and_prepare_data.py) 构建独立物理目录 `data/t13_isolated/{dev, confirm, observed_2026, forward}/`：`DEV` 严格 `<= 2021-12-31` 且遮蔽 2 条跨年 20d 标签；`CONFIRM` 严格 `2015-01-05..2025-12-31` 且零 2026+ 字节；`PartitionIsolationError` 单元测试拦截通过（[`t13_c2_partition_manifest.json`](../../../outputs/v3_research/t13/data_prep/t13_c2_partition_manifest.json)）。 |
| **4** | **2022–2025 确认期数据元数据审计（C3）** | **PASS（零收益触碰）** | [`t13_c3_confirm_data_quality_audit.json`](../../../outputs/v3_research/t13/data_prep/t13_c3_confirm_data_quality_audit.json) 核验：`894/894` 活跃中证 500 股票 `100.0%` 映射巨潮 `orgId`、`100.0%` 具备有限 A1 预测得分；4 类巨潮原始索引 **`688/688` 分片全部完整、0 缺失、0 重复 ID、0 上报总数偏差**；`2022–2025` 产出 `3,501` 条映射实质风险事件（覆盖 538 股，2022–2025 分别 `950/924/977/650` 条）及 `69` 条 2021 年末预热窗口事件。全过程零收益、零 IC、零净值计算。 |
| **5** | **单一统一核心引擎与双重封存保护（C1）** | **PASS** | [`v3_t13_confirm_runner.py`](../../../scripts/v3_t13_confirm_runner.py) 完整实现 7 个子命令（`audit`/`prepare_data`/`validate_manifest`/`dry_run_dev`/`execute_confirm`/`verify_archive`/`generate_report`），零 `NotImplementedError`。CLI 实测无授权执行 `execute_confirm` 返回退出码 `1` 并抛出 `ConfirmGovernanceError`；重复 Run ID 抛出 `DuplicateConfirmRunError`。 |
| **6** | **DEV 全流程实战彩排完成（C4）** | **PASS（7/7 门槛全过）** | 在物理隔离 `DEV` 分区完成 `dry_run_dev_2016_2021`（耗时 `1,658.7s`，[`final_verdict.json`](../../../outputs/v3_research/t13/dry_run_dev/dry_run_dev_2016_2021/final_verdict.json)）：`S1` 年化净超额 `5.477%` / `IR 1.1806`；`S2` `6.147%` / `IR 1.3323`（`Δ = +67.03 bps`, `ΔIR = +0.1517`, `NW t = 3.349`, 单侧 `p = 0.000405`, 相对回撤 `-4.86%` vs `-4.97%`, CVaR5% `-0.631%` vs `-0.640%`, `ΔTO = +0.179x`, 击败 `20/20` 正式安慰剂 `emp_p = 0.04762`, 目标权重泄漏 `= 0`）；6 组压力测试与 24 组结构匹配安慰剂全部产出。 |
| **7** | **Warm-Start 连续性数学校验** | **PASS（`< 1e-10`）** | `tests/test_v3_t13.py::test_05` 实测跨年 Warm-Start 快照与连续运行逐日净值差 `< 1e-10`（通过 `rebal_indices_override` 与 `start_day_override` 保持双周奇偶不断裂），正式确认运行前还将对 `2021-12-31 -> 2022-01-04` 快照自动执行 `< 1e-9` 硬断言。 |
| **8** | **不可变归档与防篡改哈希验证** | **PASS（11/11 文件）** | `--mode verify_archive` 校验 `dry_run_dev_2016_2021` 全部 11 个归档文件 SHA-256 `mismatches: []`、`verified: true`；单元测试证实篡改 1 字节即触发 `HASH_MISMATCH` 报错。 |
| **9** | **全历史回归单元测试 100% 通过** | **PASS（55/55 OK）** | `tests/test_v3_t07.py`、`test_v3_t09.py`、`test_v3_t10.py`、`test_v3_t11.py`、`test_v3_t12.py`、`test_v3_t13.py` 合计 **55 项测试全部 `OK`**（耗时 `56.46s`）。 |
| **10** | **最终确认协议与总体 R1–R12 验收标准启封前冻结** | **PASS** | [`06_Final_Preregistered_Protocol.md`](06_Final_Preregistered_Protocol.md) 与 [`t13_final_manifest.json`](../../../outputs/v3_research/t13/preregistration/t13_final_manifest.json) 已锁定全部参数、种子、7 项主门槛与 R1–R12 总体评级标准，并通过 `--mode validate_manifest` 全量 13/13 文件 SHA-256 核验（`valid: true`）。 |
| **11** | **人工明确启封授权** | **PENDING（等待负责人签批）** | 在收到项目负责人针对 Commit 4 冻结版本的明确书面启封指令前，**严格不执行 `--mode execute_confirm`**。 |

---

## 2. 确认前诚实披露的已知限制（均已留存，不作掩饰）

1. **Beta 事前软约束漂移**：冻结 `S1`/`S2` 沿用 T09 ADMM 700 步 QP + 后置 NTR，`2016–2021` 有 `62–64/154` 期出现轻度事前 Beta 越界（范围 `[0.916, 1.058]`，事后实现 Beta `0.966–0.969`）；为严守策略冻结承诺不临时调参，在确认期如实追踪事前/事后 Beta。
2. **内部基准权重代理与财务代理**：组合优化基准权重沿用 `raw_float_mv_cap2`（官方中证 500 逐日成分权重未公开）；A1 静态特征中 `ROE_TTM` 为 `PB/PE` 代理，收益基准统一使用真实中证 500 全收益指数 `H00905`。
3. **公告时间精度**：`60%–89%` 巨潮历史公告为日期精度，统一保守执行 `after_close`（次一交易日盘后可用）。
4. **2026 补充区间截断**：`panel_observed_2026.npz` 截至 `2026-12-08`（47 个信号周），确认期完成后仅作独立补充复核，绝不混入确认结论。

---

## 3. 授权后将立即执行的一次性确认命令

获得明确书面启封授权后，将不修改任何冻结代码与输入，直接运行（预计纯本地 CPU 耗时约 **20–25 分钟**，`0.00 CU` GPU）：

```powershell
python -B -u scripts\v3_t13_confirm_runner.py `
  --mode execute_confirm `
  --run-id confirm_2022_2025_oneshot_v1 `
  --i-explicitly-authorize-unsealing-2022-2025-confirm `
  --authorization-token <HUMAN_AUTH_TOKEN> `
  --n-formal-seeds 20 `
  --n-supp-random-seeds 200 `
  --n-supp-matched-seeds 20 `
  --n-workers 4
```

随后自动连续完成确认期报告（TS-T13-E）、全历史归因/稳健性/容量/R1–R12 综合验收（TS-T13-F）、大模型文本研究总结（TS-T13-G）、前瞻模拟交易系统与工程交付（TS-T13-H/I）、最终中文研究报告/PDF/高清图表与复盘面试简历资产（TS-T13-J/K）并推送至 GitHub。
