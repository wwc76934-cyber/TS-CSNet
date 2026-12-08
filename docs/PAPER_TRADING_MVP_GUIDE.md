# TS-T01A — 最小化模拟交易闭环操作说明（V1.0）

## 1. 架构定位与冻结基准
本模块面向课程结项复盘与 V2.0 优化策略对照基准，严格冻结并复用中期阶段验证的 **V1.0 策略（「中证500量价与基本面融合增强策略」 / `TS-CSNet` 3-seed + 因果 EMA + `Soft-Tilt`）**：
- **冻结信号锚点**：`2026-11-24`（初始资金 `10,000,000` 元，计划建仓 `422` 只、清零未配置 `78` 只）；
- **固定调仓日历**：以 `2026-11-24` 为第 0 交易日锚点，每 `10` 个 A 股交易日收盘生成调仓信号，下一交易日开盘撮合执行（`2026-11-24 → 2026-12-08 → 2026-12-22 …`）；
- **主要业绩基准**：严格采用中证 500 全收益指数 `H00905`（`000905` 价格指数仅作交易日历及辅助参考，绝不混用）。

## 2. 数据采集与策略执行分离（三步闭环）

因本地 VPN 与国内行情接口（BaoStock / AKShare）存在网络冲突，数据采集与策略执行严格分离：

1. **第一步：增量采集真实市场数据**（断开 VPN 后执行一次即可）
   ```powershell
   D:\QuantProjects\regime-factor\.venv\Scripts\python.exe -B D:\QuantProjects\tscs-alpha\scripts\09_fetch_paper_market_data.py
   ```
   数据保存至 `D:\QuantProjects\tscs-alpha\data\paper_market\`（自动复用 `data\live_202611` 缓存）。

2. **第二步：离线校验数据完整性与日期边界**
   ```powershell
   D:\QuantProjects\regime-factor\.venv\Scripts\python.exe -B D:\QuantProjects\tscs-alpha\scripts\10_validate_paper_data.py
   ```
   返回退出码 `0` 表示 `H00905`、PIT 成分快照、个股日线及 2026+ 分红送转数据完备。

3. **第三步：离线历史重放与前向模拟运行**
   ```powershell
   # 历史重放（补建 2026-11-25 至今记录，标记为 HISTORICAL_REPLAY）
   D:\QuantProjects\regime-factor\.venv\Scripts\python.exe -B D:\QuantProjects\tscs-alpha\scripts\11_paper_trading_cli.py replay

   # 后续每个交易日收盘完成采集后，前向更新（标记为 FORWARD_PAPER）
   D:\QuantProjects\regime-factor\.venv\Scripts\python.exe -B D:\QuantProjects\tscs-alpha\scripts\11_paper_trading_cli.py run-daily

   # 查看当前账户资产、持仓与相对收益状态
   D:\QuantProjects\regime-factor\.venv\Scripts\python.exe -B D:\QuantProjects\tscs-alpha\scripts\11_paper_trading_cli.py status
   ```

## 3. 输出文件清单（`outputs/paper_trading/v1/`）
- `frozen_plan_20261124/`：不可变归档（422 只原始建仓计划、全池 500 股恢复评分、模型权重与 SHA256 清单）；
- `account.json`：账户现金、市值、净值、累计费用、上次/下次调仓日、EMA 状态字典与版本号；
- `positions.csv` / `positions_history.csv`：当前持仓及逐日持仓快照；
- `orders.csv` / `trades.csv` / `signals.csv`：模拟订单、成交流水及各期完整选股评分与目标权重；
- `daily_nav.csv` / `run_log.csv` / `manifest.json`：逐日净值/基准对照、运行审计日志与版本清单。

## 4. Windows 轻量化定时调度
提供工作日收盘后（默认北京时间 `16:30`）任务注册脚本：
```powershell
powershell -ExecutionPolicy Bypass -File D:\QuantProjects\tscs-alpha\scripts\register_paper_task.ps1
```
若网络需手动切换 VPN，可保持默认离线校验模式（未更新数据时记录 `DATA_DELAYED` 并安全退出），待手动跑完 `09_fetch_paper_market_data.py` 后运行 `run_paper_daily.ps1` 或在网络畅通时加 `-FetchData` 注册全自动任务。

## 5. 已知边界与局限
- 基于日线开盘价的近似撮合（按 `preclose/open/tradestatus/isST` 校验涨跌停、停牌与整手），不模拟盘口排队深度及大单市场冲击；
- 若某历史调仓日缺少 PIT 成分快照，`replay` 默认标记为 `INCOMPLETE_REPLAY_FIXED_HOLDINGS` 并维持既有持仓估值，绝不以最新成分股替代历史成分股；
- 若尚未拉取 `H00905`，基准相对收益保持 `NaN` 并标记 `BENCH_H00905_MISSING`。
