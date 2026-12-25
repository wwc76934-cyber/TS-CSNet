# TS-T08-B：真实 PIT 财务数据中台、确定性财务算子与独立 F0–F4 预测任务报告

> **核心代码与脚本**：[collector.py](file:///C:/Users/18137/.gemini/antigravity/worktrees/tscs-alpha/ts_t07_baseline_and/tscs_alpha/v3/fundamentals/collector.py) | [operators.py](file:///C:/Users/18137/.gemini/antigravity/worktrees/tscs-alpha/ts_t07_baseline_and/tscs_alpha/v3/fundamentals/operators.py) | [v3_t08_02_collect_pit_fundamentals.py](file:///C:/Users/18137/.gemini/antigravity/worktrees/tscs-alpha/ts_t07_baseline_and/scripts/v3_t08_02_collect_pit_fundamentals.py) | [v3_t08_03_build_pit_labels_and_baselines.py](file:///C:/Users/18137/.gemini/antigravity/worktrees/tscs-alpha/ts_t07_baseline_and/scripts/v3_t08_03_build_pit_labels_and_baselines.py)  
> **实证产物**：[b4_coverage_audit.json](file:///C:/Users/18137/.gemini/antigravity/worktrees/tscs-alpha/ts_t07_baseline_and/outputs/v3_research/t08/fundamentals/b4_coverage_audit.json) | [b4_task_coverage_and_exit_recovery.csv](file:///C:/Users/18137/.gemini/antigravity/worktrees/tscs-alpha/ts_t07_baseline_and/outputs/v3_research/t08/fundamentals/b4_task_coverage_and_exit_recovery.csv) | [b4_coverage_by_year.csv](file:///C:/Users/18137/.gemini/antigravity/worktrees/tscs-alpha/ts_t07_baseline_and/outputs/v3_research/t08/fundamentals/b4_coverage_by_year.csv)  
> **本地数据落盘**（gitignored）：`data/fundamentals_t08/normalized/em_*_2009_2026.parquet` 与 `data/fundamentals_t08/research/pit_quarterly_operators_2009_2026.parquet`

---

## 一、全量历史股票池 PIT 财务采集（TS-T08-B1）

为彻底消除 TS-T07 中因 `PB_MRQ / PE_TTM` 估值近似与“24 周后仍须位于中证500面板”导致的 `10.73%` 成分股调出选择偏差，本阶段面向 **中证500 2009–2026 全部 1,710 只历史动态成分股（含全部已调出、ST 及退市标的）**，从东方财富数据中心 5 张保留真实首次公告日期 `NOTICE_DATE` 与更新日期 `UPDATE_DATE` 的接口完成确定性、分片完整性校验的季度财务报表采集：

| 数据表 | 东方财富报告名 | 采集行数 | 覆盖股票数 | 分片完整率 | 报告期范围 | `NOTICE_DATE` 有效率 | 事后重述/比较期更新率 (`UPDATE > NOTICE + 30d`) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `cpd` | `RPT_LICO_FN_CPD` | 101,262 | 1,592 | 114/114 (100%) | 2009Q1–2026Q3 | **100.0%** | 86.62% |
| `mainfinadata` | `RPT_F10_FINANCE_MAINFINADATA` | 107,818 | **1,710** | 86/86 (100%) | 2009Q1–2026Q3 | **100.0%** | 85.97% |
| `gincome` | `RPT_F10_FINANCE_GINCOME` | 107,813 | **1,710** | 114/114 (100%) | 2009Q1–2026Q3 | **100.0%** | 85.96% |
| `gbalance` | `RPT_F10_FINANCE_GBALANCE` | 103,547 | 1,661 | 114/114 (100%) | 2009Q1–2026Q3 | **100.0%** | 24.41% |
| `gcashflow` | `RPT_F10_FINANCE_GCASHFLOW` | 104,963 | 1,661 | 114/114 (100%) | 2009Q1–2026Q3 | **100.0%** | 86.14% |
| **合并主面板** | `unified_master` | **107,825** | **1,710** | **542/542 (100%)** | **2009Q1–2026Q3** | **100.0%** | **91.45%** |

### 1.1 关键数据治理发现（原始公告日期 vs 事后比较期重述）
- **日期 PIT 100% 精确**：与 `RPT_DMSK_FN_*` 覆盖原公告日不同，上述 5 张表均完整保留了真实首次公告日 `NOTICE_DATE`（及 `cpd` 的秒级入库时间 `EITIME`），合并面板 `first_available_date` 有效率达 **100.0%**，且满足 `first_available_date >= report_period` 的严格约束，确保任意标签成熟时间截断零前视。
- **财务数值重述边界诚实声明**：东方财富 F10 财报表在后续会计年度比较期更新时会刷新该行数值（表现为 `UPDATE_DATE > NOTICE_DATE + 30d` 的行占比达 **`91.45%`**）。因此：
  1. **作为事后真实经营结果标签（Task F0–F4）**：使用最新经审计/修正的财务数字衡量真实经营成果在方法论上是恰当的，且其可用时间严格锁定在真实 `first_available_date`；
  2. **作为历史输入特征（`N4–N6`）**：存在约 `91%` 的比较期会计口径重述/更新风险（如新收入准则/同一控制并购重述），因此我们在 TS-T08-C/F 中同时完整报告 **零财务重述风险的纯预告数值基线 `N3`** 与 **叠加历史财报的 `N4–N6`**，供后续接入付费/学校原始未重述 PIT 财报库（如 CSMAR/Wind 首次披露表）对照复核。

---

## 二、确定性单季度与 TTM 财务算子设计（TS-T08-B2）

在 [operators.py](file:///C:/Users/18137/.gemini/antigravity/worktrees/tscs-alpha/ts_t07_baseline_and/tscs_alpha/v3/fundamentals/operators.py) 中实现了零依赖、可复现的财务算子库，并由 [test_v3_t08.py](file:///C:/Users/18137/.gemini/antigravity/worktrees/tscs-alpha/ts_t07_baseline_and/tests/test_v3_t08.py) `test_03–test_05` 全量自动化单测验证：

1. **严格日历季度累计转单季**：通过 `(stock_code, shift_quarter(report_period, -1))` 精确键查找（严禁简单 `df.shift(1)` 防止跳季错位），按 `Q1 = YTD_Q1`、`Q2 = YTD_H1 − YTD_Q1`、`Q3 = YTD_Q3 − YTD_H1`、`Q4 = YTD_FY − YTD_Q3` 拆出独立单季度营业收入、毛利、营业利润、归母净利润、扣非归母净利润与经营现金流净额。
2. **精确 TTM 与平均资产/权益**：`TTM(q) = YTD(q) + FY(y-1) − YTD(q-4)`（Q4 直接等于 `FY`），平均总资产 `AvgAssets = 0.5 * (TA_q + TA_{q-4})`，平均归母权益同理，剔除 `<= 10^6` 元的极端负/零权益噪声。
3. **亏损企业与近零基数防爆处理**：针对 A 股预告样本中大量扭亏、首亏与低基数企业，采用 **资产标准化单季同比利润变动** $\Delta \text{Profit}_q / \text{AvgAssets}_q$（截断于 `[-0.25, +0.25]`）作为核心连续预测目标，彻底消除分母近零/变号爆炸问题，同时保留传统百分比同比供参考。
4. **金融企业特殊处理**：依据 `mainfinadata.ORG_TYPE` 识别 `2,835` 条银行/保险/证券行，将其毛利率、毛利率同比变化及存货/应收周转率显式设为 `NaN`（不适用），而非错误填零。
5. **盈利质量核心指标**：构建扣非利润同比（`sq_core_np_yoy_scaled`）、营业利润同比、营收同比、单季毛利率与营业利润率同比变化、单季 ROE/ROA 同比变化、Sloan (1996) 应计项目 `Accruals = (TTM_NP − TTM_OCF) / AvgAssets`、经营现金流盈利匹配度 `OCF / max(|NP|, 0.01*AvgAssets)` 及非经常性损益占比。

---

## 三、严格拆离当期兑现与未来独立季度（TS-T08-B3）

针对 TS-T08-A 揭示的“预告利润机械进入 TTM 估值”缺陷，本阶段建立了 **5 类严格分离的预测任务**，每条事件的历史输入特征严格限定 `hist_fin_available_at < pub_date`，每个预测任务独立绑定其终止报告期的真实 `label_available_at`：

| 任务编号 | 经济定义与覆盖季度 | 与预告报告期 $Q_t$ 是否重叠 | 标签成熟时间 `label_available_at` | 核心研究定位 |
| :--- | :--- | :---: | :--- | :--- |
| **Task F0** | `Forecast-to-Actual`：预告报告期 $Q_t$ 正式财报实际增速及兑现误差（`actual − amp_004/100`） | **是（当期兑现）** | $Q_t$ 正式财报 `first_available_date` | 严格区隔对照（非未来预测） |
| **Task F1** | `Next Independent Quarter`：严格位于 $Q_t$ 之后的**下一个独立单季 $Q_{t+1}$** 的扣非净利同比/营业利润同比/毛利率变化 | **否（零重叠）** | $Q_{t+1}$ 正式财报 `first_available_date` | **核心主任务 1** |
| **Task F2** | `Future Two Independent Quarters`：严格位于 $Q_t$ 之后的**连续两个独立单季 $(Q_{t+1}+Q_{t+2})$** 合计扣非净利/营业利润同比与现金流质量 | **否（零重叠）** | $\max(\text{avail}(Q_{t+1}), \text{avail}(Q_{t+2}))$ | **核心主任务 2** |
| **Task F3** | `Earnings Persistence`：业绩改善是否连续延续至 $Q_{t+1}$ 与 $Q_{t+2}$（二分类：`g_{t+1}>0 且 g_{t+2}>0`；及连续均值） | **否（零重叠）** | $Q_{t+2}$ 正式财报 `first_available_date` | **核心主任务 3** |
| **Task F4** | `Downside Fundamental Risk`：未来两季出现单季扣非亏损、利润跌幅超总资产 2% 或大幅负经营现金流冲击（二分类） | **否（零重叠）** | $Q_{t+2}$ 正式财报 `first_available_date` | **核心风险任务** |

> 单元测试 `test_05_f0_vs_f1_f2_zero_overlap` 已从数学上证明：向预告报告期 $Q_t$ 的单季利润注入 `+2,500 万元` 扰动会显著改变 Task F0，但 **Task F1 与 Task F2 保持逐比特完全不变（误差 `< 1e-12`）**。

---

## 四、数据质量、样本覆盖与成分股调出恢复审计（TS-T08-B4）

在 DEV（2013–2021）全部 `7,041` 条清洗后中证500业绩预告事件上（Walk-Forward 测试期 2016–2021 强制执行 `label_available_at <= 2021-12-31` 以防任何 2022 年财报泄入 DEV）：

| 预测任务 | DEV 匹配率 | 截断 `<=2021-12-31` 有效数 | WF 测试期（2016–2021）有效数 | 有效企业数 | **留存成分股覆盖率** | **24 周内调出成分股覆盖率（T07 为 0%）** | 正例比例（二分类） |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `F0_Forecast_to_Actual` | 99.77% | 7,021 | 4,606 | 717 | 99.75% | **100.00%** | — |
| `F0_Realization_Error` | 95.40% | 6,713 | 4,402 | 710 | 95.32% | **96.19%** | — |
| **`F1_NextQ_DeductNP`** | **99.96%** | **6,916** | **4,496** | **709** | **99.97%** | **99.83%** | — |
| `F1_NextQ_GrossMarginChg` | 98.22% | 6,795 | 4,395 | 695 | 98.21% | **98.34%** | — |
| **`F2_Future2Q_DeductNP`** | **100.00%** | **6,733** | **4,313** | **698** | **100.00%** | **100.00%** | — |
| **`F3_Persist_Binary`** | **100.00%** | **6,733** | **4,313** | **698** | **100.00%** | **100.00%** | 42.71% |
| **`F4_Downside_Risk`** | **100.00%** | **6,733** | **4,313** | **698** | **100.00%** | **100.00%** | 37.91% |

### 4.1 缺失机制与边界截断说明
- 2013–2020 年各年 `F1`/`F2` 匹配率与截断前可用率均达 **`99.8%–100.0%`**；
- 2021 年发布的部分三季报/年报预告对应的未来独立季度财报（`2021Q4 / 2022Q1 / 2022Q2`）在 2022 年才正式披露，严格按 `label_available_at <= 2021-12-31` 剔除后，2021 年 `F1` 保留 `81.27%`、`F2` 保留 `53.47%`——完全杜绝 DEV 样本穿越至 2022 确认期。
- 全量 7,041 条事件中仅 **3 条** 缺失 `F1` 标签（均系大幅亏损后终止上市/极早缺失财报企业，中位预告增幅 `-173.17%`），几乎不存在系统性样本缺失偏差。
