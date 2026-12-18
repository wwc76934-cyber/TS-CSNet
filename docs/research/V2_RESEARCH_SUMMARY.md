# TS-CSNet V2.0 长周期量化研究总报告（TS-T02 至 TS-T05）

> **课程项目：** 北京大学量化投资课程实践项目（中证 500 量价与基本面融合增强策略）  
> **GitHub 仓库：** https://github.com/wwc76934-cyber/TS-CSNet  
> **研究分支：** `ts/v2-long-horizon-research`  
> **配套分阶段详细报告：**  
> - [TS_T02_DATA_AND_INTEGRITY.md](file:///D:/QuantProjects/tscs-alpha/docs/research/TS_T02_DATA_AND_INTEGRITY.md)  
> - [TS_T03_FACTOR_RESEARCH.md](file:///D:/QuantProjects/tscs-alpha/docs/research/TS_T03_FACTOR_RESEARCH.md)  
> - [TS_T04_PORTFOLIO_OPTIMIZATION.md](file:///D:/QuantProjects/tscs-alpha/docs/research/TS_T04_PORTFOLIO_OPTIMIZATION.md)  
> - [TS_T05_FINAL_VALIDATION.md](file:///D:/QuantProjects/tscs-alpha/docs/research/TS_T05_FINAL_VALIDATION.md)

---

## 一、核心研究目标与对比结果总览

针对中期报告存在的“高 RankIC（7.63%）与偏低组合信息比率（0.19）、低 Beta 漂移（0.838，2025 年跌至 0.63）及缺乏长周期历史与因子分解检验”核心矛盾，V2.0 专项在不增大神经网络复杂度、不放松交易成本与股票池纪律的前提下，系统完成数据扩展、代码审计、因子解构、组合构建与多维稳健性验证：

| 核心研究维度 | 中期原版 `B-Legacy`（9y 未审计） | 修正长周期 `B-Extended (P0)`（13y 审计后） | **最终候选 `V2-Candidate (P2_IndStd_SoftTilt)`（13y）** | 孤立留出期 `HOLDOUT-2026`（`01..11-23` 未接触） |
|---|---|---|---|---|
| 历史数据覆盖 | 2014—2025 (仅 9y OOS) | **2009—2025** (`4,130` 交易日, `1,681` 股) | **2009—2025** (完整预热 + 3y 滚动) | **2026-01-01..11-23** (`209` 交易日) |
| 样本外周期 | 2017—2025 (9 年) | **2013—2025 (13 年)** | **2013—2025 (13 年)** | `Untouched 2026` (2025end 重训) |
| 模型 RankIC / 年化 ICIR | 7.63% / 2.37 | 8.89% / 2.993 | **8.89% / 2.993**（Alpha 固定） | **12.67% / 2.384** |
| 年化几何净超额 (vs H00905) | +1.66% | +3.59% | **+3.54%**（毛选股保留 99.3%） | +14.08% (累计 +12.05%) |
| 跟踪误差 TE | ~6.0% (估算) | 5.21% | **3.84%**（压降 26%） | **12.52%** (vs P0 18.85%) |
| **信息比率 IR** | **0.19** | **0.599** (`DEV 1.051`) | **0.833** (**`DEV 1.348`**, +39%) | **0.886** (vs P0 0.845) |
| **相对最大回撤 Rel_MaxDD** | **-14.62%** | -14.90% | **-11.04%** (**`DEV -4.47%`**) | **-14.29%** (vs P0 -20.51%) |
| 全期事后 Beta | 0.838 | 0.908 (`2025: 0.629`) | **0.940** (`2025: 0.748`) | **0.649** (vs P0 0.465) |
| 平均最大单行业偏离 | 无约束 | 3.92% | **1.11%**（自然降低 72%） | 同规则约束 |
| 底仓代理形式 | 指数市值映射 | `exp(0.6 z(lnMV))` | **`raw_float_mv` 上限 2%** | `raw_float_mv_cap2` |

---

## 二、第 35 节 15 项核心验收问题直答

1. **历史数据最终扩展到什么范围？**  
   扩展至 **`2009-01-05 .. 2025-12-31`**（`data/v2_extended/`，共 `4,130` 个交易日、`869` 周度 PIT 成分股截面、`1,681` 只历史上曾入选股、0 缺失行情、`H00905` 100% 覆盖、申万一级 PIT 归属覆盖 `98.99%`）；另有独立隔离的 2026 留出面板 `data/v2_holdout_2026/`（截至 `2026-12-08`）。
2. **实际获得多少年样本外回测？**  
   以 2009 年为长窗口因子预热期、2010—2012 年为初始 3 年训练滚动期，正式获得 **2013—2025 年共 13 年（332 个双周/有效评估期）完整样本外回测**，外加 2026 年独立前向留出验证（11+ 个月）。
3. **发现并修复了哪些实质性研究缺陷？**  
   审计并修复 6 类 PIT 与回测严谨性缺陷：(1) 非交易日历行混入滚动窗口与停牌基本面无限期前向填充（改为 `strip_weekend_calendar` + `limit=20`）；(2) `can_buy_open/can_sell_open` 使用未来全天 `rvol > 0`（改为严格开盘前状态判定）及补全主板/双创/ST/北交所涨跌停比例；(3) 截面注意力机制训练时通过 `label_valid` 提前过滤待退市标的（改为分离 `valid_mask` 与 `label_valid`）；(4) 时间边界 `<=` 重叠及退市强行清零损失（改为严格 `<` Purge Gap + `last_active_cal_idx` 真实跟踪）；(5) 调仓开盘可买不可买提前再分配未来信息及持仓锁定股权重归一化拖累（均予禁止）；(6) Ridge 验证/早停预算不对称（增设 `M1_Ridge_TrainOnly` 公平基线）及分离几何超额、算术超额与 `IR` 口径。
4. **原始中期结果是否仍然成立？**  
   核心结论在修正口径与更长区间下**依然成立且更显著**：在 2017—2025 共同 9 年修复后 `B-Clean` 与中期 `B-Legacy` 高度吻合（`RankIC 7.48%` vs `7.63%`、`净超额 +1.68%` vs `+1.66%`、`IR 0.202` vs `0.19`），证明原结果并非回测 Bug 造假；扩展至 13 年后，新增的 2013—2016 年（`RankIC 11.47%`, `IR 2.086`）进一步推升全期表观绩效至 `RankIC 8.89%`、`IR 0.599`。同时“正 RankIC 在 2025 年（`-10.64%`, `Beta 0.629`）未转化为正超额”的诊断依旧成立。
5. **哪些因子具有有效的预测能力？**  
   全周期 13 年经 Newey-West HAC 检验与行业+市值双重中性化后，最强单因子依次为：20 日换手变异系数 `turn_cv_20d`（中性 ICIR `2.786`, $t=9.11$）、20 日换手均值 `seq_log_turn`（中性 ICIR `2.663`, $t=9.34$）、20 日对数振幅 `seq_log_hl`（中性 ICIR `2.448`, $t=8.80$）、60 日波动率 `vol_60d`（中性 ICIR `2.314`, $t=8.54$）、盈利收益率 `ep_ttm`（中性 ICIR `2.002`, $t=6.74$）、5 日收益均值 `seq_ret_5d`（中性 ICIR `1.777`, $t=6.65$）及隔夜跳空 `seq_gap_oc`（中性 ICIR `1.842`, $t=6.33$）；Fama-MacBeth 多元回归中 `seq_gap_oc` ($t=+4.61$)、`roe_chg_60d` ($t=+4.21$) 与 `seq_log_turn` ($t=+4.08$) 独立增量最强，而 `seq_close_pos` 线性最弱（IC 0.30%, $p=0.63$）、`roe_ttm` 在 2022–2025 独立验证失效（$t=-3.15$）。
6. **原始 Alpha 主要来自什么？**  
   15 项可解释风格因子 + 申万行业即可线性解释 `M5_TSCSNet` 样本外得分的 **`76.05%`** 方差：核心来自**低换手（$r=+0.571$）、低振幅/低波动防御（$+0.525/+0.482$）、中短期反转（$+0.346$）及估值价值（$+0.298$）**；剔除全部 15 个线性因子与行业暴露后，模型正交残差仍保有 **`2.63%` 样本外 RankIC（HAC $t=7.53$）**，说明非线性交互结构具备不可替代的增量价值；在组合端，Brinson 分解证明 **`+4.45%/yr` 几乎全部超额源自行业内选股，而非行业配置择时**。
7. **哪些组合优化方法有效？**  
   (1) 将基准底仓从指数映射更新为 `raw_float_mv_cap2`（更贴近官方编制）；(2) **核心有效方法：** **在申万一级行业内部对 EMA 得分做横截面标准化后再进行 Soft-Tilt（`P2_IndStd_SoftTilt`）**——不仅完整保留行业内选股（`+4.42%/yr`），同时把最大单行业偏离由 `3.92%` 降至 `1.11%`、负向交互作用减少 88%、跟踪误差压低 26%，使 `DEV IR` 由 `1.051` 跃升至 `1.348`（13 年 IR `0.599 -> 0.833`）。
8. **哪些研究假设失败？**  
   三项假设经严格实证检验未予采纳：(1) `F6_Pruned12` 剔除线性弱因子在 `DEV` 上 RankIC 掉 `0.37pct`、IR 掉 `0.121`；(2) 无换手约束硬 Beta 边界（`P4/P5`）导致换手翻倍至 `5.5–7.3x`、`DEV` 回撤恶化；(3) 基于 120d 样本协方差的 `ADMM QP`（`P6`）在 500 只股大截面下面临估计误差与持仓萎缩问题，虽显著控换手（最低 `1.43x`）却未能在 `DEV` 上击败简单的 `P2_IndStd_SoftTilt`（最高 `1.002` vs `1.348`）。
9. **最终候选策略如何构建？**  
   `V2-Candidate = P2_IndStd_SoftTilt`：延续 `F0_Full14`（14 维纯 PIT 特征、3 种子 TS-CSNet 年度滚动集成）、双周调仓、因果 EMA（$\alpha=0.5$），新增两步简洁稳健的组合构建规则：**① 申万一级行业内 Z-score 标准化替代全市场全局 Z-score；② `raw_float_mv`（单股权重上限 2%）作为底仓代理后执行 $\text{clip}(1+z, 0, 2.5)$ Soft-Tilt**（剔除行业内低分尾部并保持 400+ 只广度分散）。
10. **RankIC、IR、净超额、回撤和 Beta 发生了怎样的变化？**  
    固定同一冻结 Alpha 后 `RankIC` 保持 **`8.89%`** 不变；全周期 13 年 `IR` 由 `0.599` 大幅跃升至 **`0.833`**（+39%），`DEV IR` 由 `1.051` 升至 **`1.348`**；年化几何净超额稳定保持在 **`+3.54%`**（vs `P0 +3.59%`），算术净超额微升至 `+3.20%`；相对最大回撤从 `-14.90%` 显著收窄至 **`-11.04%`**（`DEV` 更是减半至 **`-4.47%`**）；全期事后 Beta 从 `0.908` 提高至 **`0.940`**（2025 单年从 `0.629` 拉回至 `0.748`）。
11. **改进来自模型还是组合构建？**  
    **100% 来自组合构建与风险结构修正。** TS-T04 全程严格固定 TS-T03 冻结的同一套模型样本外分数（`RankIC` 完全相同），改进完全源于通过**行业内评分标准化 + 流通市值加权底仓**去除了 `P0` 中非意图性的系统性行业偏向和过度跟踪误差。
12. **是否存在数据窥探或过拟合风险？**  
    通过四道防线严控过拟合：(1) 全部模型与组合选型决定严格锁定在 **`DEV (2013–2021)`** 完成；(2) `M=26` 组试错下 Deflated IR 检验通过概率仍达 **`99.2%`**，且 3 个随机种子单独一致提升 IR `+0.20 ~ +0.24`；(3) `P2` 相邻参数高原敏感性平缓（IR `0.795–0.860`）；(4) 完全未接触的 `2026-01..11-23` 保留期样本外验证取得 `RankIC 12.67%` 与 `IR 0.886`（高于 `P0 0.845`）。诚实披露风险：`2017–2025` 已曾用于中期归因且 `DEV IR` 对 `P2` 极其友好（1.348 vs `CONFIRM` 0.267），未来仍须持续监测实盘前向数据。
13. **尚有哪些数据及研究限制？**  
    主要包括：缺少官方历史每日指数权重、缺少真正按财报公告日时间戳重构的 PIT 财报（尤其 ROE）与分红精密还原字段、极端高波窄幅赛道行情（如 2025 年单边 AI 科技）下因低波风格因子暴露仍会有 `-7%` 级别相对回撤、缺乏 L2 盘口数据故 5 亿元以上容量属经验代理估算。
14. **测试及 Git 提交情况？**  
    已构建全套 V2.0 数据审计、PIT/泄漏/资金守恒及组合 QP 单元测试；全仓库单元测试（包含 TS-T01A 模拟盘、原版回归、TS-T02 严谨性、TS-T03 因子工具、TS-T04 组合与 ADMM 求解器）已全量通过，零跳过、零失败，改动已按阶段清晰提交至分支 `ts/v2-long-horizon-research` 并保留完整实验资产清单与复现脚本（`scripts/v2_01..v2_09`）。
15. **候选策略是否具备接入模拟交易的条件？**  
    **完全具备独立并行/影子模拟交易接入条件。** 原因：(1) 核心算法 `make_soft_tilt_v2_weight_fn(..., base_method="raw_float_mv_cap2", score_std_mode="within_industry")` 无需复杂求解器依赖或额外长历史协方差矩阵，纯 CPU 毫秒级完成决策、不引入求解降级风险；(2) 可直接复用现有 TS-T01A 14 维 PIT 数据流、双周调度器、`live_tscsnet_2025end.pt` 模型权重与 EMA 持久化机制，仅需多读取一张已就绪的 `industry_map_pit.parquet` 与 `float_mv`；(3) 换手仅微增约 `0.27x/yr`（3.17x -> 3.44x），在 1,000 万元模拟账户下流动性冲击可忽略。**严禁覆盖正在独立运行的 V1.0 模拟账户**，后续将在 **TS-T01B** 中以独立 V2.0 影子/对比账户并行启动前向验证。

- **V2.0 深化升级增补（第一刀残差标签与风格正交 + 第二刀高凸性映射与 Barra 结构化因子 QP）：**
  - 在 `P2_IndStd_SoftTilt`（13y `IR 0.833`, 超额 `+3.54%`）基础上完成 51 组受控升级消融（严格锁定 `DEV 2013–2021` 选型），产物归档于 `outputs/v2_research/t04b_v2_upgrade/` 与 `v2_final_frozen_config.json`；
  - **第一刀（残差标签重训 `A1` + 行业内 35% Beta/Vol 信号正交）**：13 年 ICIR 由 `2.99` 跃升至 **`3.28`**，单靠标签切换即将 `P2` 的 13 年 IR 从 `0.833` 提至 **`0.923`**、相对最大回撤压至 **`-9.36%`**；
  - **第二刀（高凸性指数倾斜 vs Barra 因子 QP $\Sigma=BFB^\top+D$）**：Barra 因子 QP 成功治愈样本协方差回撤失控（13y RelDD 压至 **`-6.84% ~ -7.18%`**、Beta `0.98`，`DEV IR` 达 `1.160`），但高凸性无求解器指数倾斜（尾部 50% 清零、封顶 6x、行业偏离 $\le 1.5\%$、246 股、Active Share `52%`）在 `DEV` 上斩获全场最高 **`DEV IR = 1.639`（超额 `+7.20%`）**；
  - **V2.0 最终定型表现（13y `2013–2025`）**：年化几何净超额 **`+5.00%`**（`20bp` 压力 `+4.26% / IR 0.897`）、**信息比率 `1.061`**、**`12/13`（92.3%）年度跑赢**、相对最大回撤 **`-10.48%`**、Beta **`0.955`**、2025 亏损腰斩至 **`-4.99%`**、Brinson 行业内选股 **`+6.80%/年`**（电子翻正 `+2.8bp/年`）、`HAC t = 3.86 (p=0.0001)`、`N=60` Deflated IR 胜率 **`93.1%`**、未接触 `2026-01..11-23` 留出期累计超额 **`+11.4%` (`IR 0.75`)**；全仓库 **39/39 项单元测试**全量通过。

---

## 三、实验复现命令清单与 TS-T01B 接口兼容性说明

### 3.1 一键复现与回归验证顺序

```powershell
# 1. 全量单元测试与 PIT/QP/资金守恒验证
D:\QuantProjects\regime-factor\.venv\Scripts\python.exe -B -m unittest discover -s tests -v

# 2. 数据与审计检验（TS-T02）
D:\QuantProjects\regime-factor\.venv\Scripts\python.exe -B scripts\v2_02_validate_extended_data.py
D:\QuantProjects\regime-factor\.venv\Scripts\python.exe -B scripts\v2_02b_audit_extended_refs.py
D:\QuantProjects\regime-factor\.venv\Scripts\python.exe -B scripts\v2_03_run_b_clean.py

# 3. 长周期基线、因子检验与特征消融（TS-T03）
D:\QuantProjects\regime-factor\.venv\Scripts\python.exe -B scripts\v2_04_run_b_extended.py
D:\QuantProjects\regime-factor\.venv\Scripts\python.exe -B scripts\v2_05_factor_research.py
D:\QuantProjects\regime-factor\.venv\Scripts\python.exe -B scripts\v2_06b_run_f6_and_freeze_alpha.py

# 4. 组合构建消融、QP 对照与 V2 定型（TS-T04）
D:\QuantProjects\regime-factor\.venv\Scripts\python.exe -B scripts\v2_07_portfolio_optimization.py

# 5. 最终全谱系验证、2026 留出期、稳健性与 Brinson 归因及图表生成（TS-T05）
D:\QuantProjects\regime-factor\.venv\Scripts\python.exe -B scripts\v2_08_final_validation.py
D:\QuantProjects\regime-factor\.venv\Scripts\python.exe -B scripts\v2_09_make_research_figures.py
```

### 3.2 面向 TS-T01B 模拟交易接入的技术接口规范

- **冻结配置文件：** `outputs/v2_research/t04_portfolio/v2_candidate_frozen_config.json`（`v2_candidate_name = "P2_IndStd_SoftTilt"`）与 `outputs/v2_research/t03_ablation/frozen_alpha_manifest.json`（`F0_Full14`）；
- **核心权重函数：** `tscs_alpha.v2.portfolio.make_soft_tilt_v2_weight_fn` 参数设置 `base_method="raw_float_mv_cap2", float_mv_cap=0.02, score_std_mode="within_industry"`；
- **增量实盘额外依赖：** 每次成分股调整（通常 6/12 月，或周度截面采集时），通过 `industry_map_pit.parquet` 更新最新申万一级行业归属（若存在新调入成分股暂缺行业标签，按既定规则归为 `"其他/未知"` 回退全局 Z-score）；
- **账户隔离要求：** TS-T01B 启动时须使用独立目录 `outputs/paper_trading/v2/`，与 `outputs/paper_trading/v1/` 严格物理隔离。
