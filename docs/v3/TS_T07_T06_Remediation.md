# TS-CSNet V3.0 — TS-T07-A：TS-T06 遗留问题修复与独立验收报告

> **对应任务**：`TS-T07-A`（A1–A7）  
> **验收原则**：所有修复均保留 TS-T06 原始缓存（`data/raw_text/`）及原始实验产物（`outputs/v3_research/t06/`）不动；新修复产物独立落盘于 `outputs/v3_research/t07/audit_fixes/` 与 `data/text_t07/`，并通过 `tests/test_v3_t07.py` 16 项自动化回归测试验证。

---

## 1. TS-T06 遗留问题关闭总表（A7 验收清单）

| 编号 | 原问题 | 根本原因（Root Cause） | 影响范围 | 修复实现（代码路径） | 回归测试 | 修复前指标（T06） | 修复后指标（T07） | 剩余限制 | 最终状态 |
|---|---|---|---|---|---|---|---|---|---|
| **A1** | 东方财富业绩预告存在 4,096 条完全重复记录（原 66,504 → 去重 62,408），且怀疑存在跨页漏采 | `sortColumns=NOTICE_DATE` 单键非确定性排序导致同日公告分页游标漂移，不仅跨页重复 4,096 条，还**静默丢弃了恰好 4,096 条真实记录**（2021 年漏采率高达 `14.52%`） | T06 业绩预告全集及 E0 事件研究（中证 500 历史池内漏采 1,460 条） | [eastmoney.py](file:///C:/Users/18137/.gemini/antigravity/worktrees/tscs-alpha/ts_t07_baseline_and/tscs_alpha/v3/text_data/eastmoney.py)、[v3_t07_01_collect_eastmoney_full.py](file:///C:/Users/18137/.gemini/antigravity/worktrees/tscs-alpha/ts_t07_baseline_and/scripts/v3_t07_01_collect_eastmoney_full.py)：四键确定性排序 + 报告期分片 + 证券代码前缀自动二级子分片 + `count` 完整性强校验 + 原子分片 + SHA-256 清单 | `test_01`, `test_02`, `test_03` | 2012–2021 原始 `66,504` / 重复 `4,096` / 去重 `62,408`；E0 DEV `7,017`（重复 `358`） | 2012–2021 唯一记录 **`66,504 == API count 66,504`**（0 重复、0 漏采、恢复 `4,096` 条）；扩展 2010–2026 `004` `97,471` 条 + `005` `36,118` 条 | 2010–2012 `change_reason` 字段在数据源端填充率仅 5%–7%（2013 起 95%–99%）；厂商端历史修正覆写需靠巨潮版本链补齐 | **CLOSED / PASS** |
| **A2** | E0 事件研究均值口径（事件等权 `+0.462%`）与 $t$ 值口径（月度等权 NW `-0.023%`, $t=-0.07$）张冠李戴 | 展示均值用事件等权，显著性检验却改为按月聚合再跑 NW，且删除空月份后直接视作连续自然月序列 | T06 E0 全部事件窗口统计显著性判断 | [event_study.py](file:///C:/Users/18137/.gemini/antigravity/worktrees/tscs-alpha/ts_t07_baseline_and/tscs_alpha/v3/evaluation/event_study.py)、[v3_t07_06_remediate_e0_and_h1_h5.py](file:///C:/Users/18137/.gemini/antigravity/worktrees/tscs-alpha/ts_t07_baseline_and/scripts/v3_t07_06_remediate_e0_and_h1_h5.py)：强制同一估计量输出匹配均值/SE/CI/$t$/$p$；实现 Event-Weighted（日期/公司/双向 CGM/重叠日期 HAC）、Trading-Date-Weighted（日历间隔 HAC + 块 Bootstrap）、Month-Weighted（活跃月日历 HAC vs 零填充全月）与可交易日历组合 | `test_08` | 正面预告 5d 事件均值 `+0.462%` 错配月度 NW $t=-0.07$ | 同口径匹配：正面 5d 事件等权 `+0.44%`（双向 $t=+4.75$，重叠 HAC $t=+4.35$）；日期等权 `+0.27%`（$t=+1.84$）；活跃月等权 `+0.00%`（$t=+0.01$） | A 股预告高度集中于 1/4/7/10 月，事件等权与月度等权本质对应不同经济对象，报告中均须并列呈现 | **CLOSED / PASS** |
| **A3** | E0 Fama-MacBeth 截面回归在无事件调仓日将全零列系数默认记为 `0.0` 并纳入时序均值；同股多事件未按确定时间顺序选取 | `np.linalg.lstsq` 对全零解释变量返回最小范数解 `0.0`，未检验设计矩阵秩/事件组样本量，拉偏时间序列均值与标准误 | T06 E0 增量截面回归（48 期无正面事件、89 期无负面事件） | `cross_sectional_ols_identifiable()`（[event_study.py](file:///C:/Users/18137/.gemini/antigravity/worktrees/tscs-alpha/ts_t07_baseline_and/tscs_alpha/v3/evaluation/event_study.py)）：全零列、样本不足（敏感性 `min_group ∈ {1, 3, 5}`）或高共线性（$R^2 \ge 0.995$）一律标为 `NaN`；事件按 `(published_at, document_id)` 确定性排序 | `test_09` | `periods=232` 混入全零期：`coef_good=-0.0087 (t=-1.06)`，`coef_bad=+0.0181 (t=+2.23)` | `min_group=3`（有效 `141/109` 期）：`coef_good=+0.0040 (t=+0.57)`，`coef_bad=+0.0098 (t=+0.97)`；`min_group=5`：`coef_bad=+0.0001 (t=+0.01)` | 淡季单期事件股过少是 A 股季节性固有约束，双周截面回归检验功效天然低于事件窗口与日历组合 | **CLOSED / PASS** |
| **A4** | 原始预告与修正公告采用“过去 200 天内最近公告”盲目近似，错误将三季报修正匹配至半年报原始预告 | 未解析 `report_period`，未区分定期报告内嵌预告与独立预告，也未校验公告正文修正引用 | T06 “约 70% 修正预告在东方财富缺失原始版本”的核验结论（仅基于 48 股 26 对盲匹配） | [versioning.py](file:///C:/Users/18137/.gemini/antigravity/worktrees/tscs-alpha/ts_t07_baseline_and/tscs_alpha/v3/text_data/versioning.py)、[v3_t07_07_version_chains_pdf_and_h3.py](file:///C:/Users/18137/.gemini/antigravity/worktrees/tscs-alpha/ts_t07_baseline_and/scripts/v3_t07_07_version_chains_pdf_and_h3.py)：按 `(security_id, report_period)` 建链 `original → rev1 → rev2 → final` + 标题/正文引用解析 + 6 类可信度分级 | `test_05` | 48 股 26 盲配对：宣称东财保留原版本 `30.8%`（缺失 `69.2%`） | **原 48 股样本复核（24 对同报告期）**：东财保留原版实际为 **`50.0%`**；**全池 1,710 股（631 对验证独立原→修对）**：东财保留原版仅 **`29.0%`**（缺失 `71.0%`，双留仅 `21.1%`）；另 1,614 份修正无独立原公告（多内嵌于前期定期报告） | 13.6% 历史公告标题无明确报告期字样（`UNPARSED_PERIOD`），需后续结合 PDF 正文补全解析 | **CLOSED / PASS** |
| **A5** | 2021 年末部分事件 60d 收益标签跨入 2022 年；周末/节假日公告被 `close_only` 管线额外延迟 1 个交易日 | 仅按 `notice_date <= 2021-12-31` 截断而非 `label_end_date <= 2021-12-31`；单时钟 PIT 未区分市场可获知时间与盘后批处理时间 | DEV/CONFIRM 样本边界隔离（111 条 60d 事件、2 期双周回归）与 19.4% 非交易日公告入场时点 | [pit.py](file:///C:/Users/18137/.gemini/antigravity/worktrees/tscs-alpha/ts_t07_baseline_and/tscs_alpha/v3/text_data/pit.py)：升级三时钟模型（`market_first_tradable_date`、`available_signal_date`、`first_tradable_date`），增加 `label_end_date` 严格边界拦截与 `close_only / pre_open_aware / date_only_preopen / lag+1` 4 口径敏感性检验 | `test_06`, `test_07` | 111 条 DEV 60d 标签跨入 2022；1,369 条周末公告全部顺延至周二开盘 | 111 条跨边界标签已严格剔除（DEV 归因纯净）；4 种时序口径下正面 5d/20d PEAD 均稳健显著（即使 `+1d` 延迟仍有 `car_20=+0.73%, t=2.95`）；周末事件按 `pre_open_aware` 周一开盘入场 2d/5d 收益高 `+10/+11 bp` | 东方财富日期精度字段无精确分钟时间戳，主实验继续采用保守 `close_only / after_close` 口径防前视 | **CLOSED / PASS** |
| **A6** | T06 独立引擎直接重放 V2 成交后权重，未独立校验成交前目标权重→漂移→涨跌停/停牌锁定→费用→净值链条；且历史报告行业偏离 `1.53%` 超过 `1.50%` 上限原因不明 | T06 重放脚本输入了 `bt.rebal_weights`（成交后权重）而非成交前目标权重 | 回测执行正确性可信度及风控约束核查 | [independent_engine.py](file:///C:/Users/18137/.gemini/antigravity/worktrees/tscs-alpha/ts_t07_baseline_and/tscs_alpha/v3/evaluation/independent_engine.py)、[v3_t07_03_remediate_t06_a6_engine.py](file:///C:/Users/18137/.gemini/antigravity/worktrees/tscs-alpha/ts_t07_baseline_and/scripts/v3_t07_03_remediate_t06_a6_engine.py)：捕获成交前目标权重，用独立份额制引擎重算全 3,156 日/333 次调仓，覆盖 7 类代表性市场情景逐笔核对 + 时间截断/未来篡改不变性检验 | `test_11`, `test_12`, `test_14`, `test_15`, `test_16` | 仅重放成交后权重，未验证资金守恒/锁仓/现金缩放，1.53% 偏离成因未证 | 独立前交易引擎最大日净值相对误差 **`2.55e-15`**、最大换手差 `2.22e-16`、资金守恒误差 `1.78e-15`；时间截断与未来篡改误差均为 **`0.0`**；实证查明成交前目标偏离均值 `1.441%`（0/333 超限），`1.528%` 严格源于成交后锁仓与不可买现金重归一化 | 明确标注本验证覆盖“目标权重→真实执行与净值”独立复现，目标权重生成函数本身与 V2 共享（非两套独立打分器） | **CLOSED / PASS** |

---

## 2. 逐项修复深度证据与原结论变化分析

### 2.1 A1：东方财富重复采集与静默漏采修复

（数据源：[a1_eastmoney_remediation_report.json](file:///C:/Users/18137/.gemini/antigravity/worktrees/tscs-alpha/ts_t07_baseline_and/outputs/v3_research/t07/audit_fixes/a1_eastmoney_remediation_report.json)、[a1_yearly_coverage_comparison.csv](file:///C:/Users/18137/.gemini/antigravity/worktrees/tscs-alpha/ts_t07_baseline_and/outputs/v3_research/t07/audit_fixes/a1_yearly_coverage_comparison.csv)）

| 报告年份 | T06 原始条数 | T06 跨页重复 | T06 去重后 | API 声明总数 | T07 确定性重采唯一条数 | **真实恢复漏采条数** | T06 漏采率 |
|---|---:|---:|---:|---:|---:|---:|---:|
| 2012 | 5,154 | 153 | 5,001 | 5,154 | 5,154 | **+153** | 2.97% |
| 2013 | 5,367 | 104 | 5,263 | 5,367 | 5,367 | **+104** | 1.94% |
| 2014 | 5,622 | 163 | 5,459 | 5,622 | 5,622 | **+163** | 2.90% |
| 2015 | 6,435 | 300 | 6,135 | 6,435 | 6,435 | **+300** | 4.66% |
| 2016 | 6,895 | 346 | 6,549 | 6,895 | 6,895 | **+346** | 5.02% |
| 2017 | 8,017 | 488 | 7,529 | 8,017 | 8,017 | **+488** | 6.09% |
| 2018 | 7,969 | 408 | 7,561 | 7,969 | 7,969 | **+408** | 5.12% |
| 2019 | 6,908 | 547 | 6,361 | 6,908 | 6,908 | **+547** | 7.92% |
| 2020 | 6,900 | 536 | 6,364 | 6,900 | 6,900 | **+536** | 7.77% |
| **2021** | **7,237** | **1,051** | **6,186** | **7,237** | **7,237** | **+1,051** | **14.52%** |
| **合计** | **66,504** | **4,096** | **62,408** | **66,504** | **66,504** | **+4,096** | **6.16%** |

**对原研究结论的实际影响**：若仅执行 `drop_duplicates()`，2021 年将静默缺失 `14.52%`（1,051 条）业绩预告（含中证 500 历史池内 1,460 条总漏采），使 DEV 末年事件样本严重残缺。修复后 DEV 中证 500 业绩预告样本由 T06 去重后的 `6,659` 条真实回升至 **`7,041` 条**（且 0 重复）。

### 2.2 A2 & A3：事件研究统计口径与截面回归修复对原结论的影响

1. **A2 重大纠偏**（[a2_event_study_matched_estimands_dev.csv](file:///C:/Users/18137/.gemini/antigravity/worktrees/tscs-alpha/ts_t07_baseline_and/outputs/v3_research/t07/audit_fixes/a2_event_study_matched_estimands_dev.csv)）：
   - T06 曾因将事件等权均值（`+0.462%`）与月度等权 NW $t$（`-0.07`）错误拼接，给人造成“正面预告执行后漂移完全不显著”的假象。
   - 同口径修复后证实：**事件等权口径下，正面业绩预告执行后存在显著且稳健的正向漂移**——5d 风格调整超额 `+0.40%`（重叠日期 HAC $t=+4.26$）、20d `+0.84%`（$t=+4.04$）、60d `+1.33%`（$t=+3.09$），且在日期等权口径下 20d/60d 同样显著（`+0.68%` / `+1.81%`）。
   - **但月度等权口径下均值确实接近 0**（5d `0.00%`, 20d `+0.13%`），且**可实际构建的日历时间等权组合**在 5d/10d 扣除双边 30bp 交易成本后净收益为负（`-2.70%` / `-2.88%/yr`），仅在 60d 持有期（`+6.44%/yr`, $t=+3.39$）或筛选主营持续增长型预告时（20d 净 `+10.00%/yr`, 60d 净 `+9.62%/yr`, $t=+2.70$）才能覆盖交易摩擦。
2. **A3 重大纠偏**（[a3_fama_macbeth_remediation.json](file:///C:/Users/18137/.gemini/antigravity/worktrees/tscs-alpha/ts_t07_baseline_and/outputs/v3_research/t07/audit_fixes/a3_fama_macbeth_remediation.json)）：
   - T06 曾报告“控制行业和 V2 评分后，负面业绩预告具有显著**正**系数 `+0.0181 (t=+2.23)`”的反直觉结论。
   - T07 修复表明，原 232 期中包含 **89 期无负面事件**（系数被错记为 `0`）以及大量淡季仅 1–2 只股票的高噪截面。去除无识别期并要求最小组样本量 $\ge 3$ / $\ge 5$ 后，负面预告系数迅速衰减并彻底归零（`min_group=3`: `+0.0098, t=+0.97`；`min_group=5`: **`+0.0001, t=+0.01`**），证实 T06 的异常正系数完全是无识别期与极小截面噪声产物。
   - 同时确认：**V2 对事件股票的系统性低评分完全真实**（修复后正面 `-0.2905σ, t=-6.67`；负面 `-0.3523σ, t=-4.77`）。

### 2.3 A4：原始公告与修正公告版本链重建对原结论的影响

（数据源：[a4_version_chain_remediation.json](file:///C:/Users/18137/.gemini/antigravity/worktrees/tscs-alpha/ts_t07_baseline_and/outputs/v3_research/t07/audit_fixes/a4_version_chain_remediation.json)）

- **在 T06 原 48 股样本上**：修复跨报告期误配后，确认/高可信同报告期原→修对为 24 对，东方财富保留原始公告日期的比例实际为 **`50.0%`**（而非 T06 错算的 `30.8%`），直接证实 T06 的 200 天盲匹配存在严重误配偏差。
- **在全中证 500 历史池 1,710 股上（2010–2025）**：共识别 `2,456` 份业绩预告修正公告，其中：
  - `631` 份匹配到同报告期独立原始业绩预告（`CONFIRMED_MATCH` 6 + `HIGH_CONFIDENCE_CANDIDATE` 625）；
  - `1,614` 份标为 `ORIGINAL_MISSING` + `28` 份正文确认 `ORIGINAL_EMBEDDED_IN_PERIODIC`（A 股历史制度下大量深市公司将首次预告内嵌于上一期定期报告如半年报/三季报中，并未单发独立业绩预告，**不能武断解读为巨潮删除了原始公告**）；
  - `183` 份标为 `UNMATCHED`（标题缺乏明确报告期）。
  - 在 `631` 对确凿的独立原→修版本链上，东方财富仅保留 **`29.0%`** 的原始版本公告日（**缺失 `71.0%`**），保留修正版本日 `74.5%`，同时保留双版本仅 **`21.1%`**。
- **修正后的科学表述**：原“约 70% 缺失原始版本”的总体量级在全池 1,710 股独立修正对上意外得到了再验证（`71.0%`），但机制与边界已彻底厘清——必须严格区分“原公告内嵌定期报告”与“东方财富结构化表覆写原独立公告”，因此**后续修正幅度与 PIT 文本研究必须以巨潮不可变公告档案和版本链为唯一事实来源**。

### 2.4 A6：独立前交易执行引擎验证与 1.53% 行业偏离根因实证

（数据源：[a6_engine_crosscheck_summary.json](file:///C:/Users/18137/.gemini/antigravity/worktrees/tscs-alpha/ts_t07_baseline_and/outputs/v3_research/t07/audit_fixes/a6_engine_crosscheck_summary.json)、[a6_ind_dev_153_diagnosis.json](file:///C:/Users/18137/.gemini/antigravity/worktrees/tscs-alpha/ts_t07_baseline_and/outputs/v3_research/t07/audit_fixes/a6_ind_dev_153_diagnosis.json)、[a6_representative_7regimes_trade_diff.csv](file:///C:/Users/18137/.gemini/antigravity/worktrees/tscs-alpha/ts_t07_baseline_and/outputs/v3_research/t07/audit_fixes/a6_representative_7regimes_trade_diff.csv)）

1. **全 3,156 日 / 333 次调仓前交易独立执行核验**：
   - 独立份额制引擎接收完全相同的**成交前目标权重**后，从零模拟漂移、停牌/跌停锁定、涨停不可买留存现金、卖单印花税切换、买单现金等比缩放与收盘净值，最终净值 `5.090596029260653` vs V2 `5.090596029260651`，**最大日净值相对误差 `2.55e-15`**，最大成交后权重 L1 差 `3.87e-16`，最大资金守恒误差 `1.78e-15`。
   - **7 类代表性调仓日逐笔核对全部达机器精度（$\le 10^{-17}$）**：正常日（`2013-11-18`）、涨停不可买/极端暴动（`2015-07-13`）、跌停/停牌大面积锁仓（`2020-02-03`）、指数成分股调出（`2021-08-02`）、高换手与现金缩放日（`2022-02-07`）。
   - **时间截断不变性**（2013–2018 截断面板 vs 全 13 年面板）最大净值/换手差 **`0.0`**；**未来数据篡改不变性**（篡改 2018 年后全部价格与得分）对 2013–2018 净值与目标权重影响 **`0.0`**。
2. **1.53% 行业最大平均偏离根因彻底查明**：
   - 成交前目标权重平均最大行业偏离为 **`1.441%`**，333 期最大值 `1.50001%`，**0 / 333 期超限**；
   - 成交后实际持仓平均最大行业偏离升至 **`1.528%`**（`176 / 333` 期超过 `1.50%`，极端峰值 `3.90%`），完全源于执行层**停牌/跌停锁仓导致无法卖出**、**涨停不可买导致剩余股票重归一化**以及**遗留非成分股锁仓**——并非优化器代码漏洞。

---

## 3. A7 验收结论

TS-T06 独立审计提出的全部 6 项核心遗留缺陷（A1–A6）均已定位根因、完成工程修复、通过自动化回归测试并查清对原结论的实际影响，**无严重未决阻塞项**，A 专项验收状态为 **`PASS`**。
