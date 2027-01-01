# TS-T13-H：TS-CSNet V3.0 前瞻模拟交易系统架构、运行手册与离线演练验收报告

> **账本隔离原则**：前瞻模拟交易账户统一落盘于 `outputs/paper_trading/v3_final_forward/`，**绝对不触碰、不修改**任何历史 V1/V2/T07 账本（`outputs/paper_trading/v1/`、`v2/`、`v3_forward/`）。  
> **当前实时状态**：**`FORWARD_READY_AWAITING_NEW_MARKET_DATA`**（本地最新真实行情为 `2026-12-08`，尚未收到冻结日 `2027-01-01` 之后的真实新增交易日数据；严格执行零历史回填，实时账本成交记录数 = **`0`**）。  
> **核心代码与 CLI**：[`tscs_alpha/v3/forward_paper_v3.py`](../../../tscs_alpha/v3/forward_paper_v3.py) | [`scripts/v3_t13_paper_trading_cli.py`](../../../scripts/v3_t13_paper_trading_cli.py)  
> **离线演练验收集**：[`outputs/v3_research/t13/paper_rehearsal/rehearsal_verification_summary.json`](../../../outputs/v3_research/t13/paper_rehearsal/rehearsal_verification_summary.json)

---

## 1. 系统定位与四账户同步对照架构

为解决历史研究区间已被多轮观察、必须通过真正冻结后的未来行情积累前瞻样本外证据的治理要求，TS-T13-H 建成了具备实盘级防篡改与幂等容错能力的前瞻模拟交易系统，同步维护四套独立隔离账户（初始本金各 `10,000,000 RMB`，100 股整数手撮合）：

| 账户 ID | 策略定位 | 核心规则 |
|---|---|---|
| **`S0_Frozen_V2`** | 历史版本基准对照 | V2.0 冻结模型 + `EMA(0.50)` + `Exp(γ=1.5)` + `50%` 尾部清零 |
| **`S1_B0_Prime_T09_FixedProj`** | 冻结纯量化主对照 | `A1` + `EMA(0.30)` + `Hysteresis 65/35` + `20% NTR` + `Hard Beta QP [0.95, 1.05]` + 精确行业投影 `1.5%` |
| **`S2_P2_Title_Rules_HardExcl`** | 确定性风险风控对照 | `S1` + 独立纯 PIT 巨潮重大风险分类器 `p2_standalone_pure_pit_v1.0`（20td `HARD_EXCLUDE`） |
| **`FINAL_V3`** | **最终正式冻结 V3.0 主账户** | 自动锁定绑定至 TS-T13 一次性正式确认裁决胜出策略（`PASS` 绑定 `S2`，`NOT_CONFIRMED` 无条件绑定 `S1`） |

---

## 2. 全链路因果与防篡改设计

1. **实时 PyTorch 三种子推理与可重训机制**：
   - `infer_live_tscsnet_scores()` 直接加载冻结三随机种子权重 [`outputs/live_tscsnet_2025end.pt`](../../../outputs/live_tscsnet_2025end.pt)（`state_dicts` 3 种子集成），在纯 CPU 上对最新动态中证 500 500 只成分股完成横截面 `M5_TSCSNet` 打分与门控权重输出；
   - 年度滚动重训直接复用 [`tscs_alpha/v2/trainer.py`](../../../tscs_alpha/v2/trainer.py) 严格 `<` Purge Gap 流程（已在 TS-T13-A2 现场实测 3 分钟单折比特级复现），确保系统不是“只能重放缓存的死脚本”。
2. **纯 PIT 独立风险公告信号**：
   - 实时采集巨潮 `fxts`/`tbclts`/`cqdq`/`bcgz` 公告流，经 [`p2_producer.py`](../../../tscs_alpha/v3/risk_portfolio/p2_producer.py) 严格按 `close_only` + `after_close` 三时钟对齐，零历史研究表依赖。
3. **只追加 SHA-256 哈希承诺链（`commitments.jsonl`）**：
   - 每个调仓信号日收盘后、次日开盘前落盘 `predictions.csv`、`target_weights.csv`、`risk_exclusions.json`、`input_snapshot.json`，并写入 `entry_chain_hash = SHA256(payload || prev_chain_hash)`；
   - 任何对历史快照或承诺日志的 1 字节篡改，都会在 `verify_account` 与 `execute_paper` 启动前触发校验失败并中止执行；
   - **强制拒绝历史回填**：所有 `RECORD_TYPE_LIVE_FORWARD` 账户若传入 `signal_date < freeze_anchor_date`，直接抛出 `RuntimeError` 拦截。
4. **A 股真实撮合与幂等容错**：
   - 先卖后买、100 股整数手、`0.5%` 现金缓冲、A 股实盘费率（买 `0.10%` / 卖 `0.15%` 含减半印花税）、T+1 同日不可卖、开盘跌停/停牌卖锁、开盘涨停买拒、现金分红公司行为入账、开盘资金守恒硬断言（`< 1e-4 RMB`）；
   - 所有状态文件采用临时文件 + `os.replace()` 原子替换；`executed_keys` 与 `settled_dates` 保证任意重复触发均返回 `IDEMPOTENT_SKIP` 而绝不重复记账。

---

## 3. 一键式生产 CLI 全部命令清单

```powershell
# 1. 初始化四套独立实时前瞻账户（仅首次执行，锁定 config_hash 与 freeze_anchor_date）
python -B scripts\v3_t13_paper_trading_cli.py init_accounts --final-winner <FINAL_WINNER_ID>

# 2. 核查最新行情与公告数据更新状态（未达冻结日后新交易日则返回 FORWARD_READY_AWAITING_NEW_MARKET_DATA）
python -B scripts\v3_t13_paper_trading_cli.py update_data

# 3. 收盘后生成调仓信号并写入防篡改承诺链
python -B scripts\v3_t13_paper_trading_cli.py generate_signal --strategy-id FINAL_V3

# 4. 盘前只读预览 100 股整手委托清单与预估费用/换手（不修改账户状态）
python -B scripts\v3_t13_paper_trading_cli.py preview_rebalance --strategy-id FINAL_V3

# 5. 次日开盘幂等撮合执行
python -B scripts\v3_t13_paper_trading_cli.py execute_paper --strategy-id FINAL_V3

# 6. 日终估值结算与 H00905 基准对账
python -B scripts\v3_t13_paper_trading_cli.py daily_settlement --strategy-id FINAL_V3

# 7. 生成标准 Markdown 日报与月报
python -B scripts\v3_t13_paper_trading_cli.py generate_daily_report --strategy-id FINAL_V3
python -B scripts\v3_t13_paper_trading_cli.py generate_monthly_report --strategy-id FINAL_V3

# 8. 加密校验全部账户哈希链与零回填完整性
python -B scripts\v3_t13_paper_trading_cli.py verify_account --strategy-id ALL

# 9. 运行独立隔离离线边界演练（绝不污染实时账本）
python -B scripts\v3_t13_paper_trading_cli.py run_rehearsal
```

---

## 4. 离线全边界演练验证结果（`run_rehearsal` 实测）

在完全独立隔离的 `outputs/v3_research/t13/paper_rehearsal/` 目录（标注 `REHEARSAL_DRILL_ONLY`，绝不计入真实前瞻表现）完成了全部关键边界实测，结果见 [`rehearsal_verification_summary.json`](../../../outputs/v3_research/t13/paper_rehearsal/rehearsal_verification_summary.json)：

| 验证项目 | 测试场景 | 实测输出 | 结论 |
|---|---|---|---|
| **实时 PyTorch 模型推理** | 加载 `live_tscsnet_2025end.pt` 对 `2026-12-04` 500 股现算 | `500/500` 有效分、`mean=0.0, std=1.0, gate=0.44793` | **PASS** |
| **正常整手建仓与风险剔除** | 1,000 万初始资金，4 股含 1 只 P2 风险排除股 | 成交 3 股 `9,948,900 RMB`、费用 `9,948.90 RMB`、资金守恒误差 `0.0 RMB` | **PASS** |
| **重复执行与结算幂等性** | 连续两次调用 `execute_paper` 与 `daily_settlement` | 返回 `IDEMPOTENT_SKIP_ALREADY_EXECUTED` / `SETTLED`，零重复记账 | **PASS** |
| **跌停锁仓 + 停牌 + 分红现金** | 持仓股触发 P2 但一字跌停锁仓、另一股停牌、首股分红 `0.50 元/股` | `locked_positions=2`、分红精确入账 `+197,000 RMB`、资金守恒误差 `0.0 RMB` | **PASS** |
| **加密哈希链与日报月报** | 调用 `verify_account`、`generate_daily_report`、`generate_monthly_report` | `valid: true, n_commitments: 2, errors: []`，日报与月报完整落盘 | **PASS** |
| **历史回填硬拦截与篡改检测** | `tests/test_v3_t13.py` 单元测试 | 冻结前日期抛 `RuntimeError`；篡改 1 字节快照 `verify_account` 立刻检出 | **PASS** |

---

## 5. 异常告警、人工复核与实盘演进边界

- **强制暂停触发条件**：当出现 `verify_account` 失败、行情缺失超过 5% 成分股、巨潮公告采集分片未闭环、单日资金守恒误差 `> 1e-4` 或事前组合 Beta 异常偏离 `[0.85, 1.15]` 时，立即中止自动调仓并输出告警待人工核验。
- **严谨免责声明**：本系统当前具备完整的**前瞻模拟交易准入能力（`PAPER_TRADING_READY`）**，但在积累至少 6–12 个月真实前瞻样本外运行记录、接入官方中证 500 逐日成分权重并完成真实券商/EMS 滑点校准之前，**不建议直接投入无监管实盘资金**。
