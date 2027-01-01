# TS-CSNet V3.0 Release Notes（正式发布说明）

- **版本标识**：`TS-CSNet V3.0 Final Release`
- **发布分支**：`ts/v3-t13-final-validation-and-release`
- **正式冻结主策略**：**`S1_B0_Prime_T09_FixedProj`**
- **历史保留对照**：`S0_Frozen_V2`（V2.0 历史基线）、`S2_P2_Title_Rules_HardExcl`（DEV 有效但 2022–2025 一次性确认 `NOT_CONFIRMED` 的确定性风险规则观察项）
- **自动化测试状态**：`57 / 57 PASS`（`test_v3_t07`, `t09`, `t10`, `t11`, `t12`, `t13`）
- **确认与发布阶段 GPU 消耗**：`0.00 CU`（纯本地 CPU 执行）

---

## 本版核心交付亮点

1. **全链路独立审计闭环（TS-T13-A）**：完成数据血缘（1,681 动态历史中证 500 股、2,019 生效日 PIT 申万行业）、模型训练可复现性（CPU 现场从零重训 2021 折 3 种子 `TSCSNet` 达成 `max_abs_diff = 0.000000`）、组合约束与四种执行真实性（`OpenPrevW` / `ClosePrevW` / `100-Lot PreOrder` / `CloseD` + 退市 100% 减记）全量审计。
2. **独立纯 PIT 风险信号生产器与物理分区隔离（TS-T13-B / C）**：新增 [`tscs_alpha/v3/risk_portfolio/p2_producer.py`](../../../tscs_alpha/v3/risk_portfolio/p2_producer.py) 彻底脱离历史事件研究表；建立 `DEV / CONFIRM / OBSERVED_2026 / FORWARD` 物理隔离快照及双重令牌封存的统一确认运行器 [`scripts/v3_t13_confirm_runner.py`](../../../scripts/v3_t13_confirm_runner.py)。
3. **2022–2025 一次性正式确认实验与诚实回退（TS-T13-D / E）**：在 Commit `1dd7a23` 冻结预注册协议与 13/13 文件 SHA-256 指纹并获人工明确书面授权后，一次性运行 `confirm_2022_2025_oneshot_v1`（含 8 组敏感性与 340 组匹配安慰剂，11/11 归档文件防篡改封印）。`P2` 实测 `-3.91 bps/yr (NW t=-0.112, 击败 7/20)`，严格裁定 **`NOT_CONFIRMED`** 并无条件回退冻结 `S1_B0_Prime_T09_FixedProj`。
4. **全历史跨期评估、法医归因、容量测算与 R1–R12 验收（TS-T13-F / G）**：输出 13 年/10 年/确认期/2026 补充期全指标矩阵、8 维风格/Brinson/P2 事件法医归因、1M–100M RMB 真实 ADV 容量曲线、R1–R12 验收卡（`8 PASS / 4 CONDITIONAL_PASS / 0 FAIL`）与六大金融文本/LLM 研究终篇报告。
5. **生产级防篡改前瞻模拟交易系统（TS-T13-H）**：新增 [`tscs_alpha/v3/forward_paper_v3.py`](../../../tscs_alpha/v3/forward_paper_v3.py) 与 [`scripts/v3_t13_paper_trading_cli.py`](../../../scripts/v3_t13_paper_trading_cli.py)，支持四账户同步管理、实时 3 种子 PyTorch 推理、SHA-256 哈希承诺链、幂等撮合与离线全边界演练，实时账本严格保持 `FORWARD_READY_AWAITING_NEW_MARKET_DATA`（零历史回填）。
6. **全套出版级文档、16 张 300-DPI 中文图表与 PDF（TS-T13-J / K）**：交付 18 篇专项报告、20 章中文总报告与精简摘要（Markdown + PDF）、16 张真实数据中文高清图，以及全周期复盘、42 题面试题库与四大方向简历素材。

## 历史资产保护声明
- V1.0 / V2.0 / TS-T06 至 TS-T12 的全部历史模型、实验记录、原始数据缓存与历史模拟账本（`outputs/paper_trading/v1`, `v2`, `v3_forward`）均 100% 原样保留、零覆盖。
