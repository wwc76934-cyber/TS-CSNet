# TS-CSNet V3.0 — TS-T09-D：严格 PIT 历史风险事件检索与动态生命周期建模

> **模块定位**：为每一条当前风险公告构建 100% 严格时点（Point-in-Time）历史事件上下文与 8 状态事件生命周期，彻底解决 TS-T08 单篇静态抽取中出现的 `120/120 first_disclosure` 状态坍缩问题。  
> **核心代码**：[tscs_alpha/v3/risk_retrieval/\_\_init\_\_.py](../../tscs_alpha/v3/risk_retrieval/__init__.py)  
> **执行脚本**：[scripts/v3_t09_03_build_pit_retrieval_and_features.py](../../scripts/v3_t09_03_build_pit_retrieval_and_features.py)  
> **机读结果**：[outputs/v3_research/t09/retrieval/d_retrieval_and_lifecycle_summary.json](../../outputs/v3_research/t09/retrieval/d_retrieval_and_lifecycle_summary.json)

---

## 一、严格 PIT 时点边界与未来追加不变性

### 1.1 历史检索池与因果规则
- **历史全池**：整合 `2010-01-01` 至 `2021-12-31` 全量巨潮四类风险/提示公告（`fxts`、`tbclts`、`cqdq`、`bcgz`），经去重与非实质过滤后涵盖 **`1,581`** 家历史相关公司，保证即便 `2013` 年初的风险事件也拥有完整的 2—3 年历史回看窗口（`lookback_days = 730`）。
- **严格因果不等式**：对任意当前公告 $e$，仅允许满足 `hist.published_at < cur.published_at` 且 `hist.document_id != cur.document_id` 的同公司历史公告进入检索池；严禁同日或未来公告进入上下文。
- **未来追加不变性**：在 [tests/test_v3_t09.py](../../tests/test_v3_t09.py)（`test_02_03_future_append_invariance_and_pit_retrieval`）中通过自动化断言验证：在当前公告之后追加任意数量的未来重大风险公告，当前公告的检索上下文、8 状态生命周期及 10 项变化因子保持**逐字节一致**。

### 1.2 案件与主体防误合并设计
为避免同一公司不同时期多起无关诉讼/债务被错误合并，检索器内置：
- **中国裁判/仲裁案号提取**：匹配 `（YYYY）...民/刑/行/执/破/仲/财保...号` 正则（在 `1,494` 份 DEV 正文中检出 45 条正式案号）；
- **核心实体与交易对手抽取**：识别法院、银行、信托、证监会、交易所及关联企业名称；
- **时间衰减权重**：$\exp(-\Delta \text{days} / 180)$ 与 600 字符上限上下文截断，防止过长历史噪声干扰 LLM。

---

## 二、R0–R5 多层次检索体系与正文向量升级实测

系统完整实现 6 个递进检索层级：
- **R0（无历史）**：仅单篇当前公告，作为静态消融对照；
- **R1（历史规则统计）**：输出过去 365 天/180 天风险公告次数、同类风险次数、距上次公告天数及历史最高严重度；
- **R2（历史标题）**：按时间倒序提供最近最多 5 条同公司风险公告标题；
- **R3（词法 BM25 + 实体/案号）**：纯 Python 确定性 Okapi BM25（CJK 双字 + 字母数字分词）叠加案号与实体交并比；
- **R4（稠密语义 Embedding 检索）**：基于冻结 `BAAI/bge-m3` 向量计算同公司历史公告最大余弦相似度与 Top-3 最相近事件；
- **R5（混合检索）**：联合归一化 BM25（0.30）+ BGE-M3 余弦相似度（0.35）+ 精确案号匹配（0.15）+ 实体重叠（0.10）+ 同类别（0.05）+ 时间衰减（0.05）。

### Round-A 全量正文 Embedding 升级前后对比

| 指标 / 生命周期状态 | 升级前（仅 T08 标题向量） | 升级后（T09 全量 1,494 篇正文 BGE-M3 + 标题） | 变化说明 |
| :--- | :---: | :---: | :--- |
| 稠密向量覆盖率 | 4,256 / 4,256 (仅标题) | **4,256 / 4,256（其中 1,494 篇为完整正文分块向量）** | 实质风险 89.5% 升级为正文语义匹配 |
| 拥有近 365 天历史公告占比 | 66.66% | 66.66% | 全量 DEV 风险中三分之二存在既往风险记录 |
| 实质风险拥有既往实质风险占比 | 45.58% | 45.58% | 近半数实质风险为持续演化事件，非首次暴露 |
| `FIRST_DISCLOSURE`（实质风险） | 273 | **253（-20）** | 正文语义成功将 20 条标题改写但实质同源的公告重新关联至既往事件链 |
| `FOLLOW_UP`（实质风险） | 458 | **469（+11）** | 跨标题措辞变化的持续进展被准确识别 |
| `ESCALATION`（实质风险） | 196 | **204（+8）** | 原先误判为首次披露的升级事件得到恢复 |
| `MITIGATION` / `RESOLUTION` | 10 / 17 | **11（+1） / 17** | 区分利好缓解与利空结案（`resolution_adverse=5`, `resolution_favorable=12`） |

---

## 三、8 状态生命周期与 10 项动态事件变化因子

系统严格区分 **事件所处阶段（8 状态）** 与 **风险严重度变化方向**：
- 8 状态：`FIRST_DISCLOSURE`、`FOLLOW_UP`、`ESCALATION`、`MITIGATION`、`RESOLUTION`、`ROUTINE_NOTICE`、`CORRECTION`、`UNKNOWN`。
- 特别区分诉讼/调查“结案”的双面性：`RESOLUTION` 下结合最终判决/行政处罚/计提减值证据，进一步拆分 `resolution_adverse`（确认损失/败诉结案，5 例）与 `resolution_favorable`（胜诉/撤诉/清偿完毕，12 例）。

在此基础上，为全部 4,256 条 DEV 事件构造 10 项严格 PIT 动态事件变化特征，直接进入 `M2`、`M8b` 与 `M9` 预测模型：
1. `textual_novelty`（1 − 相对同公司历史标题最大词法 Jaccard 相似度）
2. `hist_semantic_distance`（1 − 相对同公司历史公告最大 BGE-M3 余弦相似度）
3. `risk_escalation`（阶段升级映射 + 严重度跃迁 + 利空结案加权）
4. `event_persistence`（同类别 365 天因果事件链持续天数）
5. `risk_recurrence`（`log1p(prior_mat_365d)`，风险复发频率）
6. `exposure_growth`（当前涉案/风险金额与同链既往最大金额的对数增长比）
7. `liability_confirmation`（生效判决/正式处罚/违约确认强度）
8. `resolution_prob`（结案/缓解明确度指标）
9. `disclosure_uncertainty`（不确定性措辞密度，按正文千字归一化）
10. `incremental_risk_info`（文本新颖度 × 实质性 × 正向升级幅度复合因子）

同时，在 [tscs_alpha/v3/risk_features/\_\_init\_\_.py](../../tscs_alpha/v3/risk_features/__init__.py) 中将 20 项强结构化 PIT 风险因子（`M0`）与 PIT 财务报表分母（总资产、归母净资产、TTM 净利润、TTM 经营现金流）完整对齐至所有 4,256 条事件，覆盖率达 **`94.36%–100.0%`**（`pit_roe_ttm 99.93%`、`pit_np_yoy 99.58%`、`pit_leverage 100%`、`beta_ewma_pit 99.95%`）。
