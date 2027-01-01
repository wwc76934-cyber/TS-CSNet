# TS-T13-A1：全项目数据质量、PIT 合规性与数据血缘独立审计报告

> **审计范围**：TS-CSNet V3.0 全链路原始行情、动态成分股、行业分类、基准指数、A1 预测得分及巨潮风险公告数据  
> **样本隔离声明**：对 `2022–2025` 及 `2026` 原始数据仅审计结构化元数据（行数、起止日期、缺失率、重复率、分片完整度与 SHA-256 指纹），**严禁计算或查看任何 2022+ 收益、IC 或组合净值**。  
> **审计脚本与机器可读产物**：[`scripts/v3_t13_01_independent_audit.py`](../../../scripts/v3_t13_01_independent_audit.py)、[`t13_a1_data_lineage_manifest.json`](../../../outputs/v3_research/t13/audit/t13_a1_data_lineage_manifest.json)、[`t13_c3_confirm_data_quality_audit.json`](../../../outputs/v3_research/t13/data_prep/t13_c3_confirm_data_quality_audit.json)

---

## 1. 核心数据资产清单与血缘关系

| Asset ID | Data Source | Dataset Version | Coverage | Available At (PIT) | Transformations | Consumer | SHA-256 (前 16 位) | Known Limitations |
|---|---|---|---|---|---|---|---|---|
| `D1_Market_Panel_13Y` | BaoStock + CSI500 PIT Members + 申万一级 PIT 行业 | `v2_panel_20261209_r1` | `2009-01-05..2025-12-31`（4,130 交易日，1,681 历史成分股） | 特征 `signal_date 15:00`；成交 `exec_date 09:30` | 去周末、仅开盘可观测可交易性、分板块涨跌停、20 日有界估值前向填充、截面缩尾 Z-score | A1 Trainer, S0/S1/S2 | `511ed42f2a606aba` | `ROE_TTM=PB/PE` 非报表 ROE；基准权重采用 `raw_float_mv_cap2` 代理 |
| `D2_A1_OOS_Scores_13Y` | `M5_TSCSNet` 3-Seed 滚动 Walk-Forward | `t04b_v2_upgrade`（14,977 参数） | `2013-01-04..2025-12-26`（666 周截面） | `signal_date 15:00` | 3 种子集成均值 + 截面 Z-score | S0, S1, S2 | `c2e1775f339265a0` | 仅存档 2025 末 `.pt` 与全历史分数缓存（A2 已实测逐位重训可复现） |
| `D3_Market_Panel_2026_Observed` | BaoStock + 2026 CSI500 | `holdout_2026` | `2025-01-02..2026-12-08`（47 周信号 `01-09..12-04`） | `signal_date 15:00` | 同 `V2PanelData` | 仅用于确认后 2026 补充复核 | `1277b0ebdc5d5299` | 非完整自然年（止于 `2026-12-08`）；历史上已被观察 |
| `D4_CNINFO_Risk_Notices` | 巨潮官方接口（`fxts`/`tbclts`/`cqdq`/`bcgz`） | `cninfo_v2_t07`（860 分片全量） | `2010-01-04..2025-12-31`（48,022 行）+ `2026`（2,716 行） | 严格三时钟 PIT（`close_only` + `after_close`） | `document_id` 确定性去重 + 冻结 10 类风险分类器 | 独立 P2 生产器（S2） | `c7c1b6d80f61f2d3` | 60%–89% 历史记录为日期精度时间戳，需保守采用次日开盘口径 |

---

## 2. 九大核心 PIT 与数据质量风险逐项核验结论

| # | 审计核验问题 | 独立实测证据 | 审计裁定 |
|---|---|---|---|
| 1 | **是否存在幸存者偏差？** | `panel_extended_2009_2025.npz` 共覆盖 **1,681 只历史成分股**（DEV 2013–2021 活跃 `1,193` 只，CONFIRM 2022–2025 活跃 `894` 只；`585` 只在 DEV 后调出指数，`286` 只在 CONFIRM 新调入；`1,083` 只股票在 2025 年底前退市或退出活跃样本，其中 `775` 只发生在 DEV 内）。 | **`PASS`（无幸存者偏差）** |
| 2 | **是否使用未来股票池？** | 每周成分股从 `data/v2_extended/members/<signal_date>.parquet` 按当期快照逐日读取；DEV 期间每周 `valid_mask` 样本数 `[min=499, med=500, max=500]`，CONFIRM 期间 `[500, 500, 500]`。 | **`PASS`** |
| 3 | **是否存在未来行业分类回填？** | 独立核查原始 `data/v2_extended/reference/industry_map_pit.parquet`：共 **`12,429` 行**、覆盖 `5,859` 只股票、`31` 个申万一级行业、**`2,019` 个不同生效日期（`1990-01-01..2026-11-20`）**，其中 **`910` 只股票包含跨期行业变更**（清晰捕捉 `2014-02-21` 申万 2014 修订 `1,066` 条与 `2021-07-30` 申万 2021 修订 `3,068` 条），`unknown_industry_rate = 0.0%`。 | **`PASS`（真实跨期 PIT 行业映射）** |
| 4 | **是否使用财报最终修订值替代历史可见值？** | 量化主模型特征 `ep_ttm`/`bp_mrq`/`roe_ttm` 来自 BaoStock 每日行情估值接口（并非事后重述财务报表，但供应商是否存在历史估值静默回填无法脱离第三方日志完全证伪）；TS-T08–T12 财务研究独立使用巨潮/AKShare PIT 公告日期财务数据。 | **`CONDITIONAL_PASS`（披露供应商估值回填不可完全证伪局限）** |
| 5 | **是否使用未来复权或交易状态信息？** | 核查 `tscs_alpha/v2/panel.py`：`can_buy_open`/`can_sell_open` 在 `strict_open_tradability=True` 下**完全移除日终 `rvol > 0`**，仅依赖开盘可观测的 `tradestatus == 1`、`open > 0`、`is_st` 及分板块历史涨跌停规则（科创板 `2019-07-22`、创业板 `2020-08-24`）；交易日历周末行数为 **`0`**。后复权因子 `hfq` 保持全序列比例一致性（用于收益率计算无未来泄漏，仅在估算真实整手股数时需注意不能用后复权绝对价代替原始股价）。 | **`PASS`** |
| 6 | **是否通过未来标签有效性筛选当期投资池？** | 模型训练与推理已分离 `valid_mask`（当期可见截面）与 `label_valid`（仅用于损失计算）；但审计发现**历史 P2 依赖的 T08 事件研究表曾隐含 `hfq_open[t0] > 0` 与 `k_pos` 成员过滤**（已在 TS-T13-B 彻底剥离，详见 [05_P2_Independent_Reconstruction.md](05_P2_Independent_Reconstruction.md)）。 | **`FIXED_IN_T13B`** |
| 7 | **停牌股票是否被静默剔除？** | `valid_mask` 保留停牌成分股（以有界 20 日估值前向填充与因果收盘价盯市），停牌当日 `can_buy_open = False`、`can_sell_open = False`；持仓停牌锁定继续持有而不强制归零；`bars_audit_warnings.csv` 仅记录 3 只股票（`sz.302132`、`sz.001872`、`sz.001914`）的 raw/hfq 行数对齐提示。 | **`PASS`** |
| 8 | **退市股票是否按最后可见价永久冻结持仓？** | `panel.py` 记录 `last_active_cal_idx`，`backtest.py` 统计 `delisted_events`，但在默认回测中退市锁定仓位按最后可见 `hfq_close_mtm` 挂账（未做自动减记）。已在 TS-T13-A4 审计中逐日核查 DEV 期间 `S0`/`S1`/`S2` 实际触碰退市锁定天数，并开展 100% 减记压力测试（详见 [04_Backtest_and_Execution_Audit.md](04_Backtest_and_Execution_Audit.md)）。 | **`CONDITIONAL_PASS`（A4 专项量化压力测试）** |
| 9 | **基准代理权重偏差？** | 缺乏中证指数公司官方历史每日成分权重，组合优化内部基准权重 `wb` 采用 `raw_float_mv_cap2`（2% 单股封顶流通市值代理）；净值评价基准严格采用官方全收益指数 **`H00905`**。因此 `wb` 与真实指数权重存在一定跟踪误差与行业代理误差（在归因报告中诚实标注代理口径）。 | **`KNOWN_LIMITATION`** |

---

## 3. 确认期（2022–2025）巨潮风险公告数据完整性体检（零收益触碰）

对 `data/text_t07/raw/cninfo_v2/manifest_cninfo_p0.json` 与 `data/text_t07/normalized/cninfo_*.parquet` 的独立元数据核查结果：

1. **分片完整性 100%**：`universe_size = 1,710` 只历史中证 500 股票，`missing_org_ids = 0`；四大风险类别（`fxts`、`tbclts`、`cqdq`、`bcgz`）合计 **`688 / 688` 分片 `complete == True`**、`0` 失败分片、**`0` 接口报告总数与唯一抓取数不匹配**（`fxts`: `29,029 == 29,029`；`bcgz`: `15,750 == 15,750`；`cqdq`: `2,625 == 2,625`；`tbclts`: `3,438 == 3,438`），所有归一化文件 `duplicate_document_id = 0`。
2. **2022–2025 动态成分股全覆盖**：2022–2025 确认期全部活跃中证 500 成分股（`894` 只）在巨潮 `org_id_map.json` 中覆盖率 **`100.00%`**（`missing = []`）；同期 `A1` 预测得分有限值覆盖率 **`100.00%`**。
3. **2022–2025 分年度公告分布稳定**：
   - `fxts`：`2,150 / 1,724 / 2,723 / 2,240`（`0` 空月）；
   - `tbclts`：`365 / 282 / 259 / 291`（`0` 空月）；
   - `bcgz`：`815 / 666 / 461 / 273`（`0` 空月）；
   - `cqdq`：`132 / 110 / 80 / 17`（2025 年 5/7/11 月为 0 条；经查 172/172 分片全部 `complete=True` 且 `reported_total == unique_fetched`，属市场澄清公告数量自然萎缩而非采集截断）。
4. **时间戳精度披露**：4 类公告含精确时分秒的比例分别为 `fxts 11.33%`、`bcgz 24.30%`、`tbclts 25.63%`、`cqdq 40.72%`，其余为日期精度（`00:00:00`），因此 P2 强制采用保守 `date_only_rule="after_close"`（杜绝盘中前视）。
5. **物理数据隔离完成（TS-T13-C2）**：[`scripts/v3_t13_03_partition_and_prepare_data.py`](../../../scripts/v3_t13_03_partition_and_prepare_data.py) 已生成物理隔离的 `DEV`（严格截断至 `2021-12-31` 并掩蔽 2 周跨年标签）、`CONFIRM`（`2015-01-05..2025-12-31`，零 2026 字节）、`OBSERVED_2026` 与 `FORWARD` 四大分区（见 [`t13_c2_partition_manifest.json`](../../../outputs/v3_research/t13/data_prep/t13_c2_partition_manifest.json)）。
