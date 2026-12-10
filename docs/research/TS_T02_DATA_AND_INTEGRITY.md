# TS-T02：长周期历史数据扩展与研究严谨性审计（完整验收版）

> **研究分支**：`ts/v2-long-horizon-research`（基于 TS-T01A 验收提交 `e93ae65` 分叉）  
> **版本范围**：`B-Legacy` 冻结、PIT 与执行审计、`B-Clean` 验证、`2009–2025`（13 年 OOS）扩展数据及 `2026` 保留集验收  
> **状态说明**：**TS-T02 全部验收条件已达成**。主研究集已成功扩展至 `2009-01-05 .. 2025-12-31`（满足 **13 年 `2013–2025` 样本外滚动回测** 最高目标），研究开发/确认/保留边界已预先锁定。

---

## 一、原始基线与运行中系统冻结清单

为严格隔离研究迭代并保护现有模拟交易闭环，已在实验开始前完成两项冻结：

1. **`B-Legacy` 中期基线冻结**（归档目录：[frozen_legacy](file:///D:/QuantProjects/tscs-alpha/outputs/v2_research/frozen_legacy/legacy_manifest.json)）：
   - 包含 `ablation_summary.csv`、`ablation_top50_summary.csv`、`yearly_breakdown.csv`、`oos_scores.npz`、`yearly_val_ic.json`、`tscsnet_gate_history.csv`、`daily_nav.csv`、`daily_excess_nav.csv`、`holding_and_attribution_summary.json`、`brinson_industry_table.csv`、`brinson_yearly_table.csv`、`style_exposure_table.csv` 共 12 份文件，全部计算并记录 SHA-256 校验值。
2. **V1.0 模拟交易闭环保护**：
   - `tscs_alpha/config.py`、`dataset.py`、`models.py`、`losses.py`、`trainer.py`、`backtest.py`、`tscs_alpha/paper_trading/*` 及 `outputs/paper_trading/v1/*` 全程保持只读不改动；截至 `2026-12-08` 净值 `1.079360`（相对 `H00905` `+1.08%`）的 V1.0 账户不受本次长周期研究影响。

---

## 二、现有本地数据资产审计与扩展缺口（T02-01）

通过离线校验脚本 [v2_02_validate_extended_data.py](file:///D:/QuantProjects/tscs-alpha/scripts/v2_02_validate_extended_data.py) 对现有原始目录 `D:\QuantProjects\csi500-alpha\data\raw` 及关联增量资产开展完整扫描，结果归档于 [validation_report.json](file:///D:/QuantProjects/tscs-alpha/outputs/v2_research/t02_data_audit/legacy_raw_audit/validation_report.json)：

| 数据资产类型 | 现有本地覆盖范围 | 完整性与质量审计结论 | 扩展缺口与处理方案 |
|---|---|---|---|
| **交易日历 (`calendar.parquet`)** | `2014-06-01 .. 2025-12-31`（2,822 行） | 存在 1 行周末非交易日异常（`2014-06-01` 周日，源于 CSIndex 指数端点日） | 在 `tscs_alpha/v2/panel.py` 中自动剔除周末；扩展抓取改用 BaoStock `query_trade_dates` 覆盖 `2009-01-01..2025-12-31` |
| **基准指数 (`000905` / `H00905`)** | `2014-06-01 .. 2025-12-31`（2,822 行） | `2015–2025` 年完整，`open/high/low` 在部分早期记录为空但 `close` 非空；`H00905` 与 `000905` 严格分离 | 需补充 `2009-01-01 .. 2014-05-31` 历史区间（`H00905` 与 `000905` 分别通过 CSIndex 拉取，严禁混用价格指数与全收益指数） |
| **历史动态成分股 (`members/`)** | `2015-01-09 .. 2025-12-26`（562 期周频快照） | 共覆盖 **1,326** 只历史上曾入选或调出中证 500 的股票（含后续调出或退市标的），每期 `499–500` 只 | 需向 BaoStock `query_zz500_stocks` 回溯 `2009-01-01 .. 2014-12-31` 周频快照，并探测 BaoStock 历史可追溯最早起始年份 |
| **个股日线行情与估值** | `1,323` 只股票（`2014-06-03 .. 2025-12-31`） | 1）原有抓取因 `abs(len(raw)-len(hfq))>5` 丢弃了 `sz.001872`、`sz.001914`、`sz.302132` 3 只成分股；<br>2）`2015` 年 `float_mv` 非空率为 `88.70%`（主要受 2015 年停牌潮期间 `turn=0` 导致），`2019–2025` 达 `99.8%+` | 1）按 `date` 对齐替代直接丢弃，恢复全部历史成分股；<br>2）对所有历史成分股增量补采 `[max(2009-01-01, 首次入选-420天) .. 2014-06-02]`，并在拼接重叠窗校验后复权尺度一致性（误差 `>1e-3` 时自动全段重采） |
| **历史行业分类 (申万一级)** | `dfl-csi-alpha/.../industry_map.parquet`（12,429 条变动记录） | 含 `start_date` 动态行业变更（最多单股 10 次变更），覆盖当前 `1,318 / 1,326`（**99.40%**）历史成分股 | 可直接用于 PIT 时点行业映射，需在扩展 `2009–2014` 成分股到位后复核覆盖率 |
| **官方历史指数权重** | 本地仅含实时单期截面（非历史 PIT） | AKShare `index_stock_cons_weight_csindex` 仅返回最新一期权重，无法提供 `2010–2025` 历史 PIT 官方权重序列 | 如实披露数据源权限边界：以市值映射代理权重为核心基准，并在 `reference/csindex_latest_weights.parquet` 校准代理参数，**绝不冒充官方历史权重** |
| **2026 年独立保留样本** | `data/paper_market` 仅覆盖 `2026-04-01 .. 2026-12-08` | 缺 `2026-01 .. 2026-03` 成分股与连续序列 | 建立独立目录 `data/v2_holdout_2026/` 与 `<=2025-12-31` 主研究集物理隔离，并标注 `2026-11-24` 后已用于 V1.0 模拟交易 |

### 数据源评估与语义限制声明

- **BaoStock 估值字段与历史修订**：`PE_TTM`、`PB_MRQ` 与交易日行情同日发布，但免费接口不提供二次修订版本时间戳；`roe_ttm = PB_MRQ / PE_TTM` 属于**估值隐含 ROE 代理**而非财务报表直采 ROE，负盈利及低净资产样本已通过 `pb > 0.05` 与 `|pe| > 1e-4` 过滤并做截面 Winsorize。
- **流通市值推导口径**：`float_mv = amount / (turn / 100)`，在极低换手或停牌日会产生缺失；V2 面板引入**因果有界前向填充（`limit=20` 个交易日）**，在严格避免未来信息的条件下消除短期停牌导致的静态因子空缺。

---

## 三、PIT 与回测执行严谨性审计及修复清单（T02-03 / T02-04）

针对 `tscs_alpha/{config,dataset,trainer,backtest,models,losses}.py` 逐行源码审计，共定位 **6 项影响研究严谨性的实现缺陷**，并全部在独立核心包 [tscs_alpha/v2](file:///D:/QuantProjects/tscs-alpha/tscs_alpha/v2/__init__.py) 中完成修复：

| 编号 | 审计模块与原始实现位置 | 问题描述与潜在偏差 | V2 修复方案（`tscs_alpha/v2`） |
|---|---|---|---|
| **#1** | `trainer.py` L209, L219<br>`TSCSNet` 截面输入掩码 | 训练与验证批次用 `label_valid[k]` 过滤传入 `TSCSNet` 的股票集合，而推理使用 `valid_mask[k]`。未来持有期停牌或退市导致标签无效的股票在训练时被提前从**截面自注意力上下文**中剔除，构成轻量未来标签泄露及训练-推理截面语义不一致 | 设置 `separate_attention_mask=True`：训练、验证与推理均向模型传入完整的当前有效成分股截面 `valid_mask[k]`，仅在损失函数与 `val_RankIC` 计算中切片 `label_valid[k]` |
| **#2** | `dataset.py` L224 & `backtest.py` L458<br>开盘可执行性前视泄露 | 1）`can_buy`/`can_sell` 包含 `rvol > 0`（开盘时尚未知晓全日成交量是否为零）；<br>2）`run_soft_tilt_backtest` 在归一化目标权重前即按执行日 `can_buy[d]` 置零并重分权重，相当于在收盘生成信号时预知次日开盘是否一字涨停 | 1）`can_buy_open`/`can_sell_open` 严格仅依赖开盘即得的 `tstat, ro, rpre, ho, is_st`（去除 `rvol > 0`）；<br>2）`weight_fn` 严格仅读取 `signal_date` 的 `sig_eligible`，次日开盘意外无法买入的买单直接保留为现金，**禁止事前重分配** |
| **#3** | `backtest.py` L465–477<br>锁定持仓资金拖累 | 当已持有股票次日跌停/停牌无法卖出（`locked`）时，未针对非锁定股票重缩放权重，直接用 `allocatable * w_tgt[j]` 导致未卖出标的对应原权重份额被无故闲置成现金 | 将未锁定标的的目标权重按比例分配至 `allocatable = max(nav_open - locked_total, 0)`，同时准确追踪锁定未成交卖出比例 |
| **#4** | `dataset.py` L90–98 & `trainer.py` L61, L73<br>涨跌幅制度与清洗边界 | 1）创业板 `sh.688` 未显式限制 `>= 2019-07-22`，创业板 ST（`2020-08-24` 注册制后）被误设为 5% 而非 20%；<br>2）Purge Gap 判断使用 `<=` 而非严格 `<`；<br>3）`calendar.parquet` 含周日非交易行 `2014-06-01` | 实现历史分板块与 ST 精确涨跌停表 `compute_board_price_limits`；启用严格 `<` Purge Gap（`label_end_date < first_val_sig / first_test_sig`）；面板构建时剥离非交易日周末 |
| **#5** | `backtest.py` L542, L546<br>收益与 IR 口径混用 | 汇总表同时呈现几何年化相对收益 `Ann_Excess` 与算术 `IR`，易被误读为 `Ann_Excess / Tracking_Error`，且缺少全期及分年 `ExPost_Beta` 与现金/未成交统计 | 在 `V2BacktestResult` 中显式分列 `Ann_Return`（几何）、`Ann_Excess`（几何相对年化）、`Ann_Arith_Excess`（算术超额）、`Simple_Ret_Diff`、`Tracking_Error`、`IR = Ann_Arith_Excess / TE` 与 `ExPost_Beta` |
| **#6** | `trainer.py` L160–167<br>线性基线样本预算差异 | `M1_Ridge` 测试打分使用 `train + val` 全量回看样本拟合（含最近 6 个月），而 `M2–M5` 模型参数仅在 `train` 上更新、`val` 仅用于早停 | 保持默认兼容以便与 `B-Legacy` 直接对照，同时在 `B-Clean` 中额外运行并报告 `M1_Ridge_TrainOnly`，量化不同训练数据预算对线性基准的影响 |

---

## 四、`B-Legacy` vs `B-Clean`（2017—2025）受控验证结果

通过脚本 [v2_03_run_b_clean.py](file:///D:/QuantProjects/tscs-alpha/scripts/v2_03_run_b_clean.py) 在同一 `2014–2025` 原始数据集上完成两层受控实验，产物归档于 [b_legacy_vs_b_clean_comparison.csv](file:///D:/QuantProjects/tscs-alpha/outputs/v2_research/b_clean/b_legacy_vs_b_clean_comparison.csv) 与 [b_clean_summary.csv](file:///D:/QuantProjects/tscs-alpha/outputs/v2_research/b_clean/b_clean_summary.csv)：

- **`B-Clean-ExecOnly`**：使用冻结的 `B-Legacy` 预测打分，仅切换至无前视泄露的严格开盘撮合引擎。
- **`B-Clean-Full`**：在干净 PIT 面板（周末剔除、估值因果前向填充、严格开盘可行性）与独立截面注意力掩码+严格 `<` Purge Gap 下全量重训 5 类模型并执行严格开盘回测。

### 4.1 五模型渐进消融对比汇总（2017—2025）

| 模型 | 版本 | RankIC | 年化 RankICIR | 年化几何收益 | 年化几何超额 | 投资组合 IR | 相对最大回撤 | 事后 Beta | 年化单边换手 |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `B0_CSI500_TR` | 基准 | — | — | +3.25% | 0.00% | 0.000 | 0.00% | 1.000 | 0.00x |
| `B1_CSI500_EW` | `B-Legacy` | — | — | +3.33% | +0.08% | -0.021 | -11.80% | — | 0.83x |
| `B1_CSI500_EW` | `B-Clean-Full` | — | — | +3.47% | +0.22% | +0.025 | -11.03% | 0.959 | 0.85x |
| `M1_Ridge` | `B-Legacy` | 4.95% | 1.73 | +4.18% | +0.91% | 0.113 | -10.18% | — | 3.01x |
| `M1_Ridge` | `B-Clean-Full` | 4.95% | 1.73 | +4.18% | +0.90% | 0.121 | -10.21% | 0.904 | 3.03x |
| `M1_Ridge_TrainOnly` | `B-Clean-Full` | **3.95%** | **1.34** | **+3.49%** | **+0.24%** | **-0.005** | **-11.51%** | **0.914** | **3.16x** |
| `M2_MLP_MSE` | `B-Legacy` | 5.88% | 1.97 | +4.76% | +1.47% | 0.195 | -12.84% | — | 3.28x |
| `M2_MLP_MSE` | `B-Clean-Full` | 5.80% | 1.94 | +4.66% | +1.37% | 0.179 | -12.87% | 0.880 | 3.28x |
| `M3_GRU_MSE` | `B-Legacy` | 5.70% | 1.85 | +4.11% | +0.83% | 0.073 | -13.04% | — | 2.91x |
| `M3_GRU_MSE` | `B-Clean-Full` | 5.84% | 1.87 | +4.15% | +0.87% | 0.084 | -13.89% | 0.873 | 2.91x |
| `M4_GRU_ICRank` | `B-Legacy` | 7.48% | 2.27 | +4.75% | +1.46% | 0.146 | -15.28% | — | 2.80x |
| `M4_GRU_ICRank` | `B-Clean-Full` | 7.46% | 2.26 | +4.76% | +1.47% | 0.154 | -15.41% | 0.840 | 2.79x |
| **`M5_TSCSNet`** | **`B-Legacy`** | **7.63%** | **2.37** | **+4.95%** | **+1.66%** | **0.187** | **-14.62%** | **—** | **2.69x** |
| **`M5_TSCSNet`** | **`B-Clean-ExecOnly`** | **7.63%** | **2.37** | **+4.98%** | **+1.68%** | **0.200** | **-14.63%** | **0.846** | **2.70x** |
| **`M5_TSCSNet`** | **`B-Clean-Full`** | **7.48%** | **2.34** | **+4.98%** | **+1.68%** | **0.202** | **-14.48%** | **0.849** | **2.85x** |

### 4.2 `M5_TSCSNet` 分年度对照与核心发现（[b_clean_yearly.csv](file:///D:/QuantProjects/tscs-alpha/outputs/v2_research/b_clean/b_clean_yearly.csv)）

| 年份 | H00905 收益 | `B-Legacy` 超额 | `B-Clean-Full` 超额 | `B-Clean-Full` IR | `B-Clean-Full` 相对回撤 | `B-Clean-Full` 事后 Beta |
|---|---:|---:|---:|---:|---:|---:|
| 2017 | -1.09% | -0.38% | -0.34% | -0.12 | -3.19% | 0.873 |
| 2018 | -32.54% | +8.22% | **+6.29%** | +2.00 | -2.17% | 0.963 |
| 2019 | +28.14% | +1.37% | +1.09% | +0.09 | -5.32% | 0.861 |
| 2020 | +22.26% | -1.75% | **+0.31%** | -0.06 | -6.35% | 0.881 |
| 2021 | +17.24% | +3.27% | +3.18% | +0.49 | -5.20% | 0.781 |
| 2022 | -18.91% | +7.64% | +7.63% | +1.99 | -1.79% | 0.926 |
| 2023 | -5.90% | +3.69% | +3.96% | +0.72 | -3.87% | 0.757 |
| 2024 | +7.68% | +4.34% | +4.46% | +0.42 | -8.26% | 0.827 |
| 2025 | +32.46% | -10.20% | **-10.29%** | -1.23 | -13.17% | **0.643** |

**核心审计结论**：
1. **中期研究核心结论在严谨修正后依然成立**：修复截面掩码泄露、开盘前视重分配与涨跌停执行口径后，`M5_TSCSNet` 仍保持 `7.48%` 样本外 `RankIC`（`RankICIR = 2.34`）、`+1.68%` 年化几何净超额与 `0.202` 组合 `IR`，渐进消融排序（线性 < MSE < ICRank < TSCSNet）完全稳健；执行期日均现金留存仅 `0.01%`、日均未成交买单占比 `0.016%`。
2. **揭示出 `M1_Ridge` 的训练预算红利**：若严格限制线性 Ridge 仅使用与神经网络完全相同的 `train_idx`（剔除最后 6 个月 `val_idx`），其 `RankIC` 由 `4.95%` 显著降至 **`3.95%`**，组合 `IR` 降至 **`-0.005`**，说明神经网络相对线性模型的结构性预测优势大于原始汇报表观差值。
3. **验证组合层矛盾的真实性与严峻性**：`B-Clean-Full` 中 `M5_TSCSNet` 全期事后 Beta 仅为 **`0.849`**，且在 2025 年市场单边大涨（`+32.46%`）中事后 Beta 进一步降至 **`0.643`**、跑输基准 `-10.29%`。这进一步确证 **TS-T03（因子暴露归因）与 TS-T04（行业、Beta 与正式组合优化）是提升组合 IR 的关键主战场**。

---

## 五、测试验证清单

已编写并运行 10 项 TS-T02 专项合规测试（[test_v2_integrity.py](file:///D:/QuantProjects/tscs-alpha/tests/test_v2_integrity.py)），涵盖未来行情追加不变性、未来分红除权后复权特征不变性、截面自注意力标签掩码隔离、严格 `<` Purge Gap、无开盘成交量前视与涨停买单留存现金、分板块/历史 ST 涨跌停规则、资金守恒与跌停锁定持仓、几何/算术超额与 IR 口径校验、周末日历剥离与缓存清单校验、以及基于真实 `2026-11-24` 截面快照的训练-推理特征完全一致性检验。

---

## 六、长周期扩展数据验收、分红与权重代理核查（13 年样本外就绪）

### 6.1 扩展主数据集与独立 2026 保留集质量审计

基于 [v2_01_fetch_extended_data.py](file:///D:/QuantProjects/tscs-alpha/scripts/v2_01_fetch_extended_data.py) 与 [v2_02_validate_extended_data.py](file:///D:/QuantProjects/tscs-alpha/scripts/v2_02_validate_extended_data.py) 完成全量拉取与离线验收（详见 [validation_report.json](file:///D:/QuantProjects/tscs-alpha/outputs/v2_research/t02_data_audit/validation_report.json) 与 [holdout2026 validation_report.json](file:///D:/QuantProjects/tscs-alpha/outputs/v2_research/t02_data_audit/holdout2026_audit/validation_report.json)）：

| 数据集 | 时间区间 | 交易日（周末数） | 周频 PIT 成分快照 | 覆盖历史标的总数 | 行情缺失/不一致 | 全收益 `H00905` 覆盖 | 申万一级行业覆盖率 |
|---|---|---|---|---:|---:|---|---|
| **主扩展研究集 (`v2_extended`)** | `2009-01-05 .. 2025-12-31` | 4,130 天（0 周末） | 869 期（`2009-01-09 .. 2025-12-26`，每期 499–500 只） | **1,681** 只（含修复的 3 只及调出/退市标的） | **0 缺失** / **0 不一致**（经按日期对齐 3 只次新/重构股警告） | **2009–2025 全部 17 年完整**（0 缺失日） | 1,664 / 1,681（**98.99%**） |
| **2026 保留集 (`v2_holdout_2026`)** | `2025-01-02 .. 2026-12-08` | 468 天（0 周末） | 47 期（`2026-01-09 .. 2026-12-04`，每期 500 只） | 553 只 | **0 缺失** / **0 不一致** | 2025–2026 完整（0 缺失日） | 553 / 553（**100.00%**） |

- **估值字段历史完整性**：`2009–2025` 年每年 `pe_ttm` 非空率为 `100.0%`、`pb_mrq` 为 `99.97%–100.0%`；`float_mv` 在 `2009–2013` 年为 `96.81%–97.67%`（`2015` 年停牌潮 `88.70%`），配合因果有界前向填充（`limit=20`）保证特征连续无泄露。
- **样本外区间资格判定**：满足最高目标 **`13y_OOS_2013_2025`**（2009 年预热 + 2010–2012 初始训练验证 + **2013–2025 共 13 年滚动样本外**）。
- 已基于 `v2_extended` 与 `v2_holdout_2026` 分别构建洁净面板 [panel_extended_2009_2025_manifest.json](file:///D:/QuantProjects/tscs-alpha/outputs/v2_research/b_extended/panel_extended_2009_2025_manifest.json)（`K=869, D=4130, S=1681`）与 [panel_holdout_2026_manifest.json](file:///D:/QuantProjects/tscs-alpha/outputs/v2_research/holdout_2026/panel_holdout_2026_manifest.json)（`K=47, D=468, S=553`）。

### 6.2 后复权公司行为一致性审计（[hfq_dividend_audit.json](file:///D:/QuantProjects/tscs-alpha/outputs/v2_research/t02_data_audit/hfq_dividend_audit.json)）

抽取 `2010–2025` 年 10 只代表性中证 500 成分股共 **116 次**真实除权除息日（含现金分红与送转股），比对真实后复权日收益率与未复权理论全收益 `(P_t*(1+送转) + 现金分红)/P_{t-1} - 1`：
- 中位绝对误差 **`1.38 bp`**（`0.000138`），均值绝对误差 **`2.98 bp`**（`0.000298`），**84.48%** 事件误差 $\le 5\text{ bp}$、**98.28%** $\le 20\text{ bp}$；而未复权价格除权日直接跌落误差均值达 `4.64%`。确认后复权特征与开盘-开盘标签无重复计息或错位问题。

### 6.3 官方单期指数权重与代理权重校准（[weight_proxy_calibration.json](file:///D:/QuantProjects/tscs-alpha/outputs/v2_research/t02_data_audit/weight_proxy_calibration.json)）

采用中证指数 `2026-11-30` 单期非 PIT 官方权重截面（500 只成分股，单股最大权重 `1.282%`，HHI `0.00310`）校准基础权重代理函数形式（披露限制：无 2010–2025 历史 PIT 官方权重，仅作结构对照而不冒充历史官方复制）：

| 权重方案 | Pearson 相关 | Spearman 相关 | 相对官方 Active Share | RMSE (bp) | 最大单股偏差 (bp) |
|---|---:|---:|---:|---:|---:|
| `EqualWeight`（等权） | — | — | 24.52% | 14.83 | 108.21 |
| `Proxy_SqrtFloatMV`（流通市值平方根） | 0.7556 | 0.6935 | 18.89% | 11.58 | 86.18 |
| `Proxy_Legacy`（`exp(0.6 * clip(z_log_mv, -3, 3))`） | **0.7947** | **0.6935** | **15.65%** | 9.15 | 58.96 |
| `Proxy_RawFloatMV` / `Proxy_CappedFloatMV_2pct` | 0.7940 | 0.6935 | 15.69% | **9.09** | **46.65** |

可见原策略 `Proxy_Legacy` 与直接流通市值比例（`Proxy_RawFloatMV`）均与官方权重保持约 `0.794` 线性相关性、将相对等权的 Active Share 由 `24.52%` 降至 `15.7%`，但仍存在约 `15.7%` 的分级靠档主动偏离，这为 **TS-T04-01 基础权重改进对照** 提供了直接量化依据。

### 6.4 预锁定研究边界（Pre-Registered Split，TS-T03 / TS-T04 实验前冻结）

为避免在 TS-T03 与 TS-T04 研究过程中发生隐蔽的数据窥探或针对 2025 年单年行情过拟合，在开展任何优化实验前正式锁定如下样本划分：

| 划分 | 时间区间 | 长度 | 研究用途与严谨性边界说明 |
|---|---|---:|---|
| **特征预热与初始训练集** | `2009-01 .. 2012-12` | 4 年 | 2009 预热 + `2010–2012` 初始滚动训练与验证，不计入样本外回测 |
| **研究开发与方法选择期 (`DEV`)** | **`2013-01 .. 2021-12`** | **9 年** | 确定单因子预测方向、评估 `F0–F6` 特征取舍、校准 Beta/行业/优化器超参 |
| **内部确认区间 (`CONFIRM`)** | **`2022-01 .. 2025-12`** | **4 年** | 检验 `DEV` 锁定方案的跨周期泛化性（如实披露：`2017–2025` 曾用于中期归因，仅可作受限内部确认，不可冒充全盲测） |
| **独立保留与前向区间 (`HOLDOUT-2026`)** | `2026-01-01 .. 2026-12-08` | 约 1 年 | 其中 `2026-01-01 .. 2026-11-23` 未被模型与优化研究触碰；`2026-11-24+` 已用于 V1.0 模拟交易 |
