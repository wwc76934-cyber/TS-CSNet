# TS-CSNet V3.0 — TS-T13 一次性独立确认实验（`2022–2025 TEXT_CONFIRM`）预注册方案

**方案状态**：**`READY_BUT_STRICTLY_SEALED`（等待项目负责人书面授权，严禁自动启封）**  
**所属分支**：`ts/v3-t12-semantic-alpha-transmission`  
**执行入口（已通过 DEV 干跑核验）**：[scripts/v3_t13_confirm_runner.py](../../scripts/v3_t13_confirm_runner.py)  
**干跑核验证据**：[t13_dry_run_dev_verification.json](../../outputs/v3_research/t12/confirm_prep/t13_dry_run_dev_verification.json)（在 `<= 2021-12-31` 上逐位复现 `F0 = 5.477% / IR 1.1806` 与 `P2 = 6.138% / IR 1.3306`，确认期硬锁 `ConfirmGovernanceError` 通过单测 [tests/test_v3_t12.py](../../tests/test_v3_t12.py) 锁定）

---

## 一、确认期样本性质与严格隔离边界

| 时间区间 | 样本性质（承接 TS-T07-B1 纪律） | TS-T13 权限与用途 |
| :--- | :--- | :--- |
| `2013–2021` | `DEV / Historical Development` | 所有模型权重、Prompt、规则阈值与组合参数已永久冻结于此 |
| **`2022–2025`** | **`Reused Historical Evaluation (for Quant) / First-Time Unsealed TEXT_CONFIRM (for Text)`** | **一次性盲评验证**（须诚实标注原量化策略 `B0_Prime` 已观察过此时期，但文本模块从未用于选型与调参；**仅允许运行一次，跑完即锁定裁定，严禁二次改参重跑**） |
| `2026–2027` | `Prospective Out-of-Sample / Previously Observed Holdout` | 不参与 TS-T13 确认选型；待 TS-T13 落锤后再做完全独立前瞻跟踪 |

---

## 二、冻结候选清单、模型与特征版本（零新增自由度）

基于 TS-T06 至 TS-T12 全部开发期严密实证（详见 [TS_T12_Final_Decision.md](TS_T12_Final_Decision.md)），TS-T13 仅冻结以下 **1 个主对照 + 1 个唯一正式晋级待确认候选 + 最多 2 个预先声明的次级研究观察项**：

| 角色 | 策略标识 | 冻结模型 / 特征 / 参数版本 | 2022–2025 所需新增算力 |
| :--- | :--- | :--- | :---: |
| **主量化基准（冻结）** | **`B0_Prime_T09_FixedProj`** | 冻结 V2.0 `A1` 残差得分、`EMA(0.30)`、滞回 `65%/35%`、20% 相对 NTR、EWMA 收缩 Beta `[0.95, 1.05]` 硬 QP、精确行业中性 `<= 1.5%`、单股 `<= 3.0%` | **`0.00 CU`** |
| **唯一正式确认候选** | **`P2_Title_Rules_HardExcl`** | TS-T09 冻结确定性重大风险公告标题规则（`HARD_EXCLUDE`, `lookback_td = 20`, `pub_date < signal_date`, 严禁调参）；需先采集 2022–2025 动态中证 500 巨潮风险公告索引（纯本地 CPU） | **`0.00 CU`** |
| *次级观察项 1（非晋级主张）* | *`C2_F4b_T11_MDA10_365d`* | `P2` + 冻结 `Qwen/Qwen3-8B-AWQ`（`rev=4da05a8edb55c6046cce958586c33b61da07bb79`, `temperature=0.0`, `PILOT_C` 原 Prompt 零改动）`w=0.10`；同步检验 **2022–2025 样本外年报 MD&A 60 日事件偏 IC**（检验预训练时间边界效应） | `~4.2 CU`（~2,200 对年报） |
| *次级观察项 2（非晋级主张）* | *`T12_M7_IR_PostEMA_NegEvas_HN1`* | `P2` + 冻结 `Qwen/Qwen3-8B-AWQ`（`PILOT_B` 原 Prompt 零改动）深市 60td PIT 历史 `0.5*z(HN1)+0.5*z(NegEvas)` 后置 `w=0.10`；同步检验 **2022–2025 深市 IR 事件偏 IC 及词典对照** | `~9.5 CU`（~2,800 节点） |

*算力可行性核验*：TS-T11 结束时实测 Colab 余额 **`20.00 CU`**（注：执行前需由人工完成一次 `colab-cli` OAuth 浏览器续签并核查到期日）。仅运行主确认项 `P2` 需 **`0.00 CU`**；若同时运行次级观察项 1（MD&A）总耗仅 `~4.2 CU`；若全套运行主项 + 双次级观察项总耗 `~13.7 CU < 20.00 CU`。

---

## 三、确认期回测规则、统计检验与不可篡改判定门槛

1. **统一交易与成本规则**：沿用动态中证 500 成分股（含调出与退市）、开盘可交易价（`can_buy_open`/`can_sell_open`）、A 股 T+1、涨跌停锁仓、双边标准实盘费用（印花税+佣金+冲击成本，同时报告 `1.5x` 成本压力测试）与精确资金守恒校验（`< 1e-8`）。
2. **正式主检验（单次校验，无需跨 20 策略寻优）**：
   - **主假设 `H-T13-Primary`**：在 `2022-01-01 .. 2025-12-31` 上，`P2_Title_Rules_HardExcl` 相对冻结 `B0_Prime_T09_FixedProj` 的年化净超额收益增量 `> 0`、ΔIR `> 0`、日度配对收益差 Newey-West 单侧 `p < 0.05`（双侧 `p < 0.10`），且相对最大回撤与 `Active CVaR 5%` 不恶化、换手增量 `<= +0.30x`、20 种子匹配随机剔除安慰剂经验 `p < 0.05`。
   - **通过裁定**：正式冻结 `TS-CSNet V3.0 = B0_Prime + P2_Title_Rules_HardExcl` 作为生产研究基线，进入 `2026+` 前瞻跟踪。
   - **失败裁定**：若 `P2` 在 `2022–2025` 未能显著跑赢 `B0_Prime`，则诚实退回纯量化冻结基线 **`B0_Prime_T09_FixedProj`**，终止对公告标题规则的额外调参。
3. **次级观察项检验（不参与主策略晋级决策，防止确认期多重检验污染）**：
   - 分别检验 `2022–2025`（特别单列 `2025` 作为逼近/超越模型知识截止日期的高可信子期！）上：(a) MD&A `RiskHeadwind` 60 日控 `A1`+完整 8 控偏 `RankIC` 是否复现；(b) IR `H-T10-N1` 下季扣非偏 `RankIC` 与 `NegEvasiveness` 毛利率偏 `RankIC` 是否复现；(c) `F4b` 与 `M7` 相对 `P2` 的组合净超额与匹配安慰剂表现。
4. **异常处理与失败保护机制**：
   - 若巨潮接口采集出现分片失败或解析率 `< 95%`，强制中断并修复数据完整性后再执行确认（严禁在残缺数据上消耗一次性确认机会）；
   - 确认脚本在读取 `> 2021-12-31` 价格前强制校验人类授权标志 `--i-explicitly-authorize-unsealing-2022-2025-confirm`，并将完整输入哈希、输出净值与随机种子一次性不可变归档至 `outputs/v3_research/t13/`。
