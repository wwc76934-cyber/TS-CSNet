# TS-T13-D：TS-CSNet V3.0 最终一次性确认实验预注册协议与总体策略验收标准

> **协议编号**：`TS-T13-FINAL-CONFIRM-V1.0`  
> **封存状态**：**`READY_FOR_CONFIRMATION — STRICTLY SEALED UNTIL EXPLICIT HUMAN AUTHORIZATION`**  
> **前置继承**：完整继承 TS-T12 预注册提交 `680e1a1d651c1d7604f31c7e3ce41865970409e8` 与最终裁决 `Decision B`（Commit `8828af7378f4c3c329b1b693f935de92b7ccb4f7`）  
> **机器可读冻结 Manifest**：[`outputs/v3_research/t13/preregistration/t13_final_manifest.json`](../../../outputs/v3_research/t13/preregistration/t13_final_manifest.json)（经 [`scripts/v3_t13_confirm_runner.py`](../../../scripts/v3_t13_confirm_runner.py) `--mode validate_manifest` 校验全部输入 SHA-256 指纹）  
> **算力约束**：**`0.00 CU`**（纯本地 CPU 执行，不启动 Colab GPU，不运行已拒绝的 LLM 观察项）

---

## 1. 冻结候选体系与不可篡改配置

本次一次性确认实验严格限定以下 **3 组冻结策略**，确认启封后严禁调整任何特征、模型、词典、窗口、阈值、权重或统计口径：

| 编号 | Strategy ID | Strategy Version | 角色定位 | 冻结核心定义 |
|---|---|---|---|---|
| **S0** | `S0_Frozen_V2` | `V2.0_Final` | 历史版本迭代对照 | 冻结 `A1` 残差得分 + `EMA(0.50)` + `orth=0.35` + `Exp(γ=1.5, cap=6.0)` + `Drop50%` + `ind_cap=1.5%` + `max_w=3.0%` |
| **S1** | `S1_B0_Prime_T09_FixedProj` | `V3.0_Quant_Baseline` | **主纯量化冻结对照** | 冻结 `A1` 得分 + `EMA(0.30)` + `Hysteresis 65%/35%` + `20% Relative NTR` + `EWMA Shrunk Beta (hl=40d)` + `Hard Beta QP [0.95, 1.05]` + `Exact Ind Projection (1.5%)` + `max_w=3.0%` |
| **S2** | **`S2_P2_Title_Rules_HardExcl`** | **`V3.0_Primary_Confirm_Candidate`** | **唯一正式晋级确认候选** | `S1` + 独立纯 PIT 风险规则生产器 [`p2_producer.py`](../../../tscs_alpha/v3/risk_portfolio/p2_producer.py)（`p2_standalone_pure_pit_v1.0`）：巨潮 4 类索引（`fxts`/`tbclts`/`cqdq`/`bcgz`）、`severity_priority` 去重、冻结 10 类正则+`source_category` 分类器、`close_only`+`after_close` 三时钟 PIT、`20` 交易日滚动窗口（`lo_td < t_avail <= d_sig`）、`HARD_EXCLUDE` 严格剔除 |

---

## 2. 样本边界、Warm Start、执行与费用冻结规则

| 维度 | 冻结主规格（启封前锁定） | 配套同步披露的敏感性对照 |
|---|---|---|
| **物理隔离数据源** | `data/t13_isolated/confirm/`（`panel_confirm_2015_2025.npz`、`scores_a1_confirm_2015_2025.npz`、`cninfo_risk_raw_confirm_2015_2025.parquet`，零 2026+ 字节） | `OBSERVED_2026` 仅在确认裁决落锤后单独复核，绝不混入确认期判定 |
| **样本性质声明** | `2022-01-01 .. 2025-12-31`：`Reused Historical Evaluation for Quant (S0/S1)` / `First-Time Unsealed Confirmation for P2 Text Increment (S2 - S1)` | 诚实披露量化基线历史已观察该区间，仅 P2 文本增量为首次启封盲验 |
| **调仓日历与 Warm Start** | **主口径（Continuous Warm-Start）**：`2015` 预热 180d Beta -> `2016–2021` 连续运行延续 `EMA`、`Hysteresis`、真实持仓、`NTR` 及 `2021-11..12` 跨年 20td P2 风险窗，**保持双周调仓奇偶锚点不断裂**，严格仅使用 `<= 2021-12-31` 信息进入 `2022-01-04`；净值在 `2021-12-31` 收盘重基为 `1.0` 后严格评估 `2022-01-01..2025-12-31` | **Cold-Start 对照**：`2022-01-04` 100% 现金重新建仓（仍保留 2021 年末 20td P2 窗与 Beta 历史） |
| **交易执行口径** | **主口径**：`open_prev_w_open_exec`（与冻结 V2/T07–T12 完全一致，确保跨期可比） | 同步必报：`close_prev_w_open_exec`（严格零同开盘 NTR）、`close_preorder_100lot_open_exec`（1,000 万 100 股预下单）、`close_prev_w_close_exec`（延迟至收盘） |
| **费用与印花税** | 真实 A 股分段费率：买 `0.10%`；卖 `0.20%`（`2023-08-28` 前）、`0.15%`（`2023-08-28` 印花税减半后） | 同步必报：`1.5x`（单边 22.5bp）、`2.0x`（单边 30bp）、统一单边 20bp |
| **业绩评价基准** | 中证 500 全收益指数 **`H00905`**；年化天数 `242`；Newey-West 滞后阶数 `lag = 10`；Moving Block Bootstrap `block = 10, B = 1,000, seed = 202607` | 内部优化权重采用 `raw_float_mv_cap2` 代理，归因时明确标注代理口径 |

---

## 3. 唯一正式确认假设 `H-T13-Primary` 与 7 项联合晋级门槛

**主假设 `H-T13-Primary`**：在 `2022-01-01 .. 2025-12-31` 上，`S2_P2_Title_Rules_HardExcl` 相对冻结 `S1_B0_Prime_T09_FixedProj` 提供独立、稳定、风险受控且具统计与经济意义的净超额收益改善。

**必须同时满足以下全部 7 项门槛，方可裁定 `PASS`**（任一不满足即裁定 `NOT_CONFIRMED` 并无条件回退 `S1`）：

| 门槛编号 | 指标定义 | 正式通过标准 | 符号方向与精确统计口径 |
|---|---|---|---|
| **G1** | 年化几何净超额增量 | `Ann_Excess_Geo(S2) - Ann_Excess_Geo(S1) > 0` | 正值为优 |
| **G2** | 信息比率增量 | `IR(S2) - IR(S1) > 0` | 正值为优（`IR = Ann_Arith_Excess / TE`） |
| **G3** | 日度配对主动收益差 HAC 检验 | Newey-West（`lag = 10`）**单侧 `p < 0.05`**（$H_1: \bar{d} > 0$） | 同步报告双侧 `p`、`NW t`、95% CI、Bootstrap CI、MDE 与检验功效 |
| **G4** | 相对最大回撤不恶化 | `Rel_MaxDD(S2) >= Rel_MaxDD(S1)` | **回撤为负数**（如 `-0.075 >= -0.080` 表示回撤更浅/不恶化） |
| **G5** | 日度主动 CVaR 5% 不恶化 | `Active_CVaR_5pct(S2) >= Active_CVaR_5pct(S1)` | **5% 左尾期望损失为负数**（如 `-0.0065 >= -0.0070` 表示尾部更优/不恶化） |
| **G6** | 年化单边换手增量约束 | `Turnover_1W(S2) - Turnover_1W(S1) <= +0.30x` | 单边换手增量不超过 0.30 倍/年 |
| **G7** | 正式 20 种子匹配随机剔除安慰剂 | 有限样本修正单侧经验 `p = (1 + n_ge) / (1 + 20) < 0.05` | 固定种子 `7001..7020`，同调仓日等数量非触发股票随机 `HARD_EXCLUDE`；需击败全部 20/20 种子（`p = 1/21 = 0.0476`），同步报告 ΔIR 经验 p 值 |

### 3.1 预注册补充稳健性安慰剂（不替代主判定 G7）
- **200 种子大样本匹配随机剔除**（种子 `8001..8200`，从 `S1` 2021-12-31 精确 Warm-Start 快照出发，严格保持相同双周奇偶与 `<1e-9` 连续性校验）；
- **6 类结构化匹配安慰剂（每类 20 种子，种子 `9001..9020`）**：`same_industry`（同行业）、`same_cap_liq`（同市值与流动性）、`same_a1_score`（同 A1 评分）、`matched_held_status`（匹配持仓状态）、`turnover_matched`（匹配被剔除持仓权重/换手冲击）、`persistent_event_level`（跨年同持久度事件级置换）。

### 3.2 裁决类别与不可逆异常治理
- **`PASS`**：全部 7 项门槛通过 -> 正式冻结 `S2` 为 V3.0 最终候选；
- **`NOT_CONFIRMED`**：任一门槛未过 -> 回退 `S1` 为冻结基线，并显式细分原因（`NEGATIVE_OR_ZERO_EFFECT` / `RISK_OR_TURNOVER_GATE_FAILED` / `POSITIVE_EFFECT_BUT_INSUFFICIENT_EVIDENCE_OR_LOW_POWER` / `POSITIVE_EFFECT_FAILED_STATISTICAL_OR_PLACEBO_GATE`），严禁将统计不显著错误解读为“证明零效应”；
- **`INVALIDATED`**：运行后发现重大数据/代码/治理缺陷 -> 永久保留原始失效归档，严禁静默覆盖或二次重跑冒充首次确认。

---

## 4. 整套量化策略最终综合验收标准（TS-T13-F6，R1–R12 启封前冻结）

无论 `P2` 确认结果如何，均在启封前冻结以下 12 维中证 500 指数增强综合验收门槛（严禁事后降标）：

| 维度 | `PASS` 标准 | `CONDITIONAL_PASS` 标准 | `FAIL` 标准 |
|---|---|---|---|
| **R1 数据可信性** | 无幸存者/未来池偏差、PIT 行业验证通过、活跃成分股与公告覆盖 `>= 99.5%` | 存在无法完全证伪的供应商估值回填或代理基准权重且已透明披露 | 存在实质幸存者偏差、未修复截断或严重数据缺失 |
| **R2 时间因果性** | 全 13 折严格 `<` Purge Gap 零违规、特征/标签/P2 零前视、50× 未来扰动不变 | — | 存在任何未修复的未来信息泄漏 |
| **R3 模型可复现性** | 现场独立重训折与缓存截面相关 `>= 0.99`（`MODEL_REPRODUCIBLE_EXACT`） | 相关 `0.90–0.99` 或仅部分可复现 | 无法重训，仅能重放历史缓存（`SCORE_REPLAY_ONLY`） |
| **R4 Alpha 预测能力** | 全期及 2022–2025 双周 OOS `RankIC > +3.0%` 且年化 `ICIR > 1.0` | `RankIC` 在 `+1.5%..+3.0%` 且为正 | 2022–2025 `RankIC <= +1.5%` 或为负 |
| **R5 组合经济价值** | 2016–2025 年化净超额 `>= +2.5%` 且 `IR >= 0.60`，且 2022–2025 年化净超额 `>= +1.0%` 且 `IR >= 0.25` | 两区间均为正但未达目标阈值 | 2022–2025 年化净超额 `<= 0%` |
| **R6 跨期稳定性** | 全期年度超额胜率 `>= 70%`、2022–2025 `>= 50%`、LOYO 全正、剔除 Top-5 股后仍正 | 整体为正但高度依赖单年或少数股票 | 胜率 `< 50%` 或剔除单一高贡献年即显著翻负 |
| **R7 风险控制** | 事后 Beta 落于 `[0.93, 1.07]`、`TE <= 6.0%`、`Rel MaxDD >= -12%`、风险硬剔除目标泄漏 `= 0` | 整体达标但事前 Beta 存在轻度松弛漂移或成交层因锁仓微越界 | Beta 严重偏离（`<0.90` 或 `>1.10`）、`TE > 8%` 或发生风险回流 |
| **R8 交易可实现性** | 年化单边换手 `<= 5.0x`、资金守恒 `< 1e-8`、`1.5x` 成本与 `100-Lot` 预下单仍保持净正超额、1,000 万资金 ADV 占比 `< 2%` | 1x 有效但 `1.5x` 成本或整手折损显著压缩超额 | 扣除真实成本或整手限制后净超额转负 |
| **R9 统计可信性** | 全期净超额 HAC `p < 0.05` 且确认期 `P2` 全部 7 项门槛 `PASS` | 全期 `S1` 统计显著但 `P2` 裁决 `NOT_CONFIRMED` | 全期不显著且 `P2` 失败 |
| **R10 工程完整性** | 独立 P2 生产器、物理隔离、不可变归档、全套单测 100% 通过、CLI 与复现文档齐全 | 存在次要非阻塞工具限制 | 核心脚本缺失、测试失败或不可复现 |
| **R11 前瞻模拟交易能力** | 支持真实增量更新、模型重训、幂等多账户哈希链账本、日报/调仓报告与边界演练通过 | 具备核心账本但依赖手工数据拉取 | 仅能事后回放，无法运行前瞻模拟交易 |
| **R12 金融文本研究贡献** | 建立多源 PIT 文本资产、严谨污染控制与诚实归因（清晰界定 LLM 负结果与 P2 确定性规则） | — | 夸大或误包装大模型效果 |

最终交付时将严格区分五层成熟度：**研究项目完成度**、**历史量化策略有效性**、**P2 独立增量有效性**、**模拟交易准入**、**实际资金交易准备程度**。
