# TS-T07-B：研究评测体系、实验预注册与补充文献精读报告

> 日期：2026-12-25  
> 分支：`ts/v3-t07-baseline-and-text`（基线提交 `014867c8ee7d07068a29af9c3dac467d74d7da18`）  
> 冻结预注册配置：`outputs/v3_research/t07/baseline/preregistration_v1.json`  
> 核心代码：`tscs_alpha/v3/evaluation/protocol.py`、`tscs_alpha/v3/evaluation/event_study.py`  
> 实验台账（含失败/否决记录）：`outputs/v3_research/t07/experiment_ledger.csv`

---

## 1. 样本区间性质重新定义（B1）

TS-T06 独立审计揭示：原 V2.0 宣称的“13 年 IR 1.061”与“2026 年未接触盲测 +11.4%”存在严重的样本复用问题——51 组候选方案在 DEV（2013–2021）与 CONFIRM（2022–2025）上的截面 IR 相关系数仅为 `-0.023`，V2.0 最终方案在 CONFIRM 排名 `28/51`，且 2026 年在全部 51 组方案中均被反复计算与打印。

自 TS-T07 起，全系统强制采用以下四级样本标签，禁止任何混淆表述：

| 区间 | 正式英文标签 | 量化策略层面性质 | 文本/事件研究层面性质 | TS-T07 允许用途 |
|---|---|---|---|---|
| **2013–2021** | `DEV / Historical Development` | 开发与选型期 | **文本开发与机制验证期**（严格按 `label_end_date <= 2021-12-31` 截断） | 诊断、消融、组合优化选型、E0/H1/H5/H3 探索与模型拟合 |
| **2022–2025** | `Reused Historical Evaluation` | **已被复用**（不可称为独立盲测） | **预留的一次性文本确认期（未接触）** | 量化基线仅作描述性跨期复核（严禁用于选型）；**文本收益结果在 TS-T07 全程严禁触发与偷看** |
| **2026-01–2026-11** | `Previously Observed Historical Evaluation` | **已被多轮观察** | 独立数据分区保存，不参与收益评测 | 仅用于 Beta/Alpha 归因诊断，绝不作为样本外盲测证据 |
| **2027-01 起（冻结后新增）** | `Prospective Out-of-Sample` | **唯一真样本外区间** | **LLM/Embedding 唯一无污染确认区间** | 通过 SHA-256 哈希链 `FORWARD_PAPER_V3` 实盘模拟账本记录 |

> [!IMPORTANT]
> **文本确认期防火墙纪律**：本阶段在隔离数据层采集并清洗了 2022–2025 及 2026 年的公开金融公告文本（且 `2026` 存储于独立 Parquet 分区），但**所有事件收益研究、H1 回归、H5 清零豁免与 H3 风险过滤实验均严格锁死在 DEV（2013–2021，标签结束日 $\le$ 2021-12-31）**。未经后续独立评审批准，不启动 2022–2025 一次性文本确认评测。

---

## 2. 冻结实验预注册总表（B2）

全部研究假设、主/次指标、基线、候选配置、统计检验、多重检验修正与选型/否决规则均在执行实验前冻结于 [preregistration_v1.json](file:///C:/Users/18137/.gemini/antigravity/worktrees/tscs-alpha/ts_t07_baseline_and/outputs/v3_research/t07/baseline/preregistration_v1.json)：

| Research ID | 研究主题 | 冻结基线 | 主指标与选型规则 | 否决规则 | 多重检验修正 |
|---|---|---|---|---|---|
| `T07-R1-TURNOVER` | 换手来源分解、交易价值与交易成本优化（C2–C5） | `B0`（冻结 V2.0）与 `B0-Clean`（精确行业约束修复） | DEV（2013–2021）配对净 IR 差值 + 3 年滚动稳定性 + 20/30bp 成本压力 + 邻近参数稳定性；候选需满足 DEV 降换手 $\ge 30\%$ 且毛收益保留 $\ge 85\%$（或明确说明权衡） | DEV 毛收益损失 $>25\%$、邻近参数不稳或在 20/30bp 压力下仍弱于 `B0-Clean` | 单因素消融族内 Holm-Bonferroni（$m=15$） |
| `T07-R2-RISK-BENCHMARK` | 2025/2026 Beta 拆解、事前 Beta 控制、11 风格归因与中证 500 代理权重（D1–D5） | `B0-Clean` 与 `B0-Efficient` | DEV 年度 Beta RMSE（相对 1.0）+ CAPM Alpha IR 保留率 + 2025/2026 诊断一致性 | 若 Beta 控制使 DEV CAPM Alpha IR 恶化 $>20\%$ 或无法收紧实现 Beta 偏差，则否决 | Beta 控制族内 Holm-Bonferroni |
| `T07-R3-EVENTS-TEXT-DEV` | 修复后 E0、H1 业绩增长质量、H5 事件股清零豁免、H3 风险事件（F1–F4） | 冻结 A1 得分 + B1 结构化数字基线 | **仅限 DEV（2013–2021，严格截断）**：口径一致的多估计量 CAR、可识别 Fama-MacBeth 回归、控制 V2+风格后的增量 IC、严格受控 H5 对照组合配对 IR | DEV 增量 $|t|<2.0$、不通过随机/风格匹配安慰剂（P1/P2/H5-B2）或延后 1 日失效（P3），如实记录负面结论 | 按假设族（E0/H1/H5/H3）分别 Holm-Bonferroni |

固定公共条件：
- 数据版本：`v2_panel_20261209_r1`（1,681 只历史成分股，2009–2025；2026 独立面板）。
- 预测模型：冻结 V2.0 A1 残差标签 3 种子 TS-CSNet（`seeds = [42, 102, 202]`），本轮不重训神经网络。
- 基准收益：官方中证 500 全收益指数 `H00905`。
- 基础费率：买入 10bp，卖出 20bp（2023-08-28 印花税减半前）/ 15bp（之后）；压力测试单边 `[0, 10, 15, 20, 30]` bp。

---

## 3. 研究评价指标与统计推断规范（B3 & B4）

所有公式已在 [protocol.py](file:///C:/Users/18137/.gemini/antigravity/worktrees/tscs-alpha/ts_t07_baseline_and/tscs_alpha/v3/evaluation/protocol.py) 与 [event_study.py](file:///C:/Users/18137/.gemini/antigravity/worktrees/tscs-alpha/ts_t07_baseline_and/tscs_alpha/v3/evaluation/event_study.py) 中统一实现：

### 3.1 统一口径约定
- **年化交易日数**：`ANN = 242.0` 交易日/年（双周调仓按 26 期/年）。
- **无风险利率假设**：$r_f = 0$。在计算相对全收益指数 `H00905` 的主动收益 $r_{x,t} = r_{p,t} - r_{b,t}$ 时 $r_f$ 自动抵消；CAPM Alpha 口径为 $\hat{\alpha}_{\text{ann}} = (\bar{r}_p - \hat{\beta}\bar{r}_b) \times 242$（当 $\hat{\beta} \approx 0.95$ 时，若取 $r_f = 2\%$，Alpha 仅变动约 $-0.10\%/\text{年}$，不影响核心结论）。
- **收益复利与超额口径**：
  - 年化几何超额（`Ann_Excess_Geo`）：$\left(\frac{\text{NAV}_p(T)/\text{NAV}_p(0)}{\text{NAV}_b(T)/\text{NAV}_b(0)}\right)^{242/T} - 1$
  - 年化算术主动收益（`Ann_Arith_Excess`）：$\overline{r_p - r_b} \times 242$
  - 跟踪误差（`TE`）：$\text{std}(r_p - r_b, \text{ddof}=1) \times \sqrt{242}$
  - 信息比率（`IR`）：$\text{Ann\_Arith\_Excess} / \text{TE}$
  - 下行主动风险：`Downside_Active_Vol` $= \sqrt{\frac{1}{T}\sum \min(r_{x,t}, 0)^2}\times\sqrt{242}$，配对 5% 日度主动 `CVaR` 与最差单月超额。

### 3.2 同日期配对策略比较（杜绝独立显著性对比）
对任意候选策略 $A$ 与基线 $B$，不比较两者的独立 $t$ 值，而是构造同日期配对差序列 $d_t = r_{A,t} - r_{B,t}$：
1. 对 $d_t$ 计算 Bartlett 核 Newey-West HAC（`lag = 10` 交易日）标准误、$t$ 值与 95% 置信区间。
2. 对 $(r_{x,A,t}, r_{x,B,t})$ 联合执行**循环移动块 Bootstrap**（`block = 20` 交易日，$B = 1000\text{–}1500$ 次，保持同期截面相关性），直接输出年化收益差与 $\Delta\text{IR} = \text{IR}_A - \text{IR}_B$ 的 95% 置信区间与双侧经验 $p$ 值。

### 3.3 过拟合控制纪律（B4）
1. **禁用全空间选最大 IR**：所有组合优化候选均按经济机制单因素消融（每类仅 2–3 个代表点），先验证机制再做有限组合（共 $\le 4$ 组）。
2. **多维稳定性门槛**：必须同时检查 3 年滚动子区间（`2013–2015`、`2016–2018`、`2019–2021`）、邻近参数网格扰动、30bp 成本压力与市场风格切换。
3. **全量台账留痕**：全部成功与失败实验一律追加记录至 `outputs/v3_research/t07/experiment_ledger.csv`，不删除负面结果。

---

## 4. 补充核心文献精读与工程转化（TS-T07 第五节）

针对 TS-T06 尚未覆盖的组合优化、交易成本、风险收缩、指数复制、盈余质量与中文金融文本主题，本阶段核实并研读了以下核心文献（明确区分全文/核心定理核验状态，不虚构未读全文）：

| 主题 | 代表论文与出版信息 | 核验状态 | 核心结论 | 对 TS-T07 工程设计的直接改变 |
|---|---|---|---|---|
| 1. 动态交易与交易成本优化 | **Gârleanu & Pedersen (2013)**, *"Dynamic Trading with Predictable Returns and Transaction Costs"*, *Journal of Finance* 68(6) | 已核实核心定理与模型结构（公开讲义/摘要） | 最优策略满足两原则：(1) **Aim in front of the target**（按因子衰减速度加权，慢衰减因子权重显著更高）；(2) **Partial adjustment**（向目标仓位平滑部分交易而非一步到位）。 | **直接指导 C3-1/C3-2**：A1 信号在 20–60 日衰减极慢（RankIC 保持 9–10%），双周一步调仓（6.5x 换手）属于过度反应；应优先评估更慢 EMA 平滑与交错分批调仓。 |
| 2. 免交易区间与滞回机制 | **Constantinides (1979, 1986)**; **Davis & Norman (1990)** (*Mathematics of Operations Research* 15(4)); **Novy-Marx & Velikov (2016)**, *"A Taxonomy of Anomalies and their Trading Costs"*, *Review of Financial Studies* 29(1) | 已核实核心定理与 RFS 摘要/核心实证结论 | 比例交易成本生成围绕最优目标的楔形**免交易区间（NTR）**（Davis-Norman 自由边界）；Novy-Marx & Velikov (2016) 实证比较多种降成本方法，证明**买入/持有滞回带（buy/hold spread / Hysteresis）是最简单且最有效的成本缓解机制**。 | **直接指导 C3-3/C3-4**：实现真正的 Davis-Norman `trade_to_edge` 边界交易与排名滞回带（如 35%/65%、40%/60%），并在 TS-T07-C 中实证复现 Novy-Marx & Velikov 结论：`C3_Hyst_35_65` 是唯一在 DEV 实现无损净 IR 提升的单机制！ |
| 3. 交易成本感知组合优化 | **Grinold & Kahn (2000)** *Active Portfolio Management*; **Boyd et al. (2017)** *Multi-Period Trading via Convex Optimization* | 经典教材与开源框架核实 | 凸优化中引入 L1 换手惩罚 $\kappa \|w - w_{\text{pre}}\|_1$ 等价于线性比例成本下的软阈值免交易带；必须基于漂移后持仓 $w_{\text{pre}}$ 且避免重复计提显式费用。 | **直接指导 C3-5/C3-6**：在 Barra 结构化风险 QP 中对齐实际漂移后持仓 $w_{\text{pre}}$，并对比轻量启发式方法与 QP 的净收益/算力性价比。 |
| 4. Beta 与协方差收缩估计 | **Vasicek (1973)** (*Journal of Finance*); **Ledoit & Wolf (2004)** *"Honey, I Shrunk the Sample Covariance Matrix"* (*JPM*) | 已核实公式与收缩机制 | 样本 Beta 与高维协方差存在严重估计误差放大；贝叶斯向先验收缩（Vasicek）与结构化目标收缩（Ledoit-Wolf）显著降低样本外预测误差。 | **直接指导 D2**：在 120d Vasicek 基础上引入快速适应市场切换的 **EWMA 贝叶斯收缩 Beta**（半衰期 40d），并在 2025–2026 体制切换期实测对比预测误差。 |
| 5. 指数编制与基准代理 | **中证指数有限公司 CSI 500（000905/H00905）编制方案**（自由流通股本分级靠档 + 半年定期调样） | 已核实官方规则概要（无免费历史官方权重） | 中证 500 采用**自由流通股本分级靠档**（剔除国有/限售/长期锁定股本后按档位靠档）并在每年 6/12 月第二个周五后定期调样，期间权重随股价**自然漂移**。 | **直接指导 D4**：构造 `float_mv^0.85`、`float_mv^0.75`（近似大盘国企低自由流通比例）及 `semi_annual_drifted`（6/12 月重置+自然漂移）共 7 种代理方案实测对比跟踪误差。 |
| 6. 盈余公告漂移与盈利质量 | **Ball & Brown (1968)**; **Bernard & Thomas (1989)** (*JAR*); **Sloan (1996)** (*The Accounting Review*); **Truong (2011)** (A 股 PEAD); **Chen, Kelly & Xiu (2026)** (arXiv 2612.17923) | 已核实经典结论与 2612.17923 摘要 | 盈利变化中现金流/主营驱动比应计/一次性项目持续性高得多（Sloan 1996）；市场对盈利文本原因存在吸收滞后（Chen-Kelly-Xiu 2026）；A 股业绩预告属强制早期披露。 | **直接指导 F1/F2**：同时引入扣非净利润预告（`005`）与主营/一次性 15 类词典分类体系，并**分别检验股票收益预测价值与未来 6 个月实际 ROE 经营预测价值**。 |
| 7. 中文金融事件抽取与 LLM 记忆污染 | **Glasserman & Lin (2023)**; **Sarkar & Vafa (2024/2025)**; **FinMTEB (2025)**; **Lopez-Lira, Tang & Zhu (2025)** (arXiv 2504.14765); **Jiang, Yan & Gao (2025)** (arXiv 2512.23847); **Wu et al. (2026)** (arXiv 2610.01213) | 核心方法/摘要已核实（见 T06 文献卡片与 T07 检索核验；SSRN/Elsevier 付费全文受限，未虚构精读） | Glasserman & Lin (2023) 首次在 GPT 金融情感回测中证实时间前视污染；Sarkar & Vafa (2024/2025) 证明单纯隐藏公司名仍可被模型通过上下文线索反推记忆；通用 MTEB 与金融 FinMTEB 相关性有限；训练窗内 LLM 记忆在统计上不可识别。 | **直接指导 G1–G4**：Embedding 同时配置 `Qwen3-Embedding-0.6B`（主）与 `BAAI/bge-m3`（2024 早权重对照）；LLM 仅做带逐字 `evidence_spans` 约束的事实抽取，内置 P4 匿名化与反事实扰动审计，并明确未来冻结后前瞻期（`Prospective OOS`）才是唯一无污染确认区间。 |

> [!NOTE]
> 仍无法直接下载全文的付费/受限论文（如 SSRN 4712248、4754678、7604180 及 Elsevier / Management Science 正文）与 T06 保持相同诚实标注，未引用任何未核实的正文细节。
