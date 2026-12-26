"""TS-T10-G & I: Generate Machine-Readable 15-Dimension Text Source Evaluation Matrix & Frozen Q1-Q10 Verdicts."""

from __future__ import annotations

from datetime import datetime
import json
from pathlib import Path
import subprocess
import sys

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from tscs_alpha.v3.paths import t10_out_dir

ALLOWED_VERDICTS = {
    "VERIFIED",
    "SUPPORTED",
    "WEAK_EVIDENCE",
    "INCONCLUSIVE",
    "REJECTED",
    "PENDING_DATA",
    "PENDING_HUMAN_REVIEW",
}


def main() -> None:
    out_dir = t10_out_dir("final")
    try:
        git_sha = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=str(ROOT)).decode().strip()
    except Exception:
        git_sha = "unknown"

    # 1. TS-T10-G: 15-Dimension Quantitative & Qualitative Source Evaluation Matrix (1-5 scale per dimension)
    matrix_rows = [
        {
            "source_id": "S3_ANNUAL_SEMI_MDA_DIFF",
            "source_name": "年报/半年报 MD&A 跨期增量 (Directional Lazy Prices)",
            "route_tier": "PRIMARY_ROUTE_1 (全市场100%沪深均衡主线)",
            "dim01_forward_info_density": 4.2,
            "dim02_incremental_vs_structured": 4.5,
            "dim03_llm_necessity_vs_rules": 4.8,
            "dim04_csi500_coverage": 5.0,
            "dim05_exchange_balance": 5.0,
            "dim06_history_continuity": 4.8,
            "dim07_pit_reliability": 4.9,
            "dim08_anti_prepricing": 4.0,
            "dim09_selection_survivorship_clean": 5.0,
            "dim10_parse_and_text_quality": 4.8,
            "dim11_fundamental_pred_evidence": 4.6,
            "dim12_return_pred_evidence": 2.5,
            "dim13_compute_cost_efficiency": 4.4,
            "dim14_ongoing_production_stability": 5.0,
            "dim15_quant_portfolio_integration": 4.5,
            "weighted_score_100": 90.7,
            "key_empirical_evidence": "99.5% CSI500年均覆盖(沪48.6%/深51.4%), 0%退市幸存者偏差; Pilot C 零样本Directional Lazy Prices对下季扣非净利RankIC=+24.15%(p=0.001, 控B0偏IC=+17.81%, p=0.034), 击败无向Lazy Prices(-1.83%), 下行风险AUC达0.7863(超B0 0.7275).",
        },
        {
            "source_id": "S1_CNINFO_IR_HISTORY",
            "source_name": "深交所投资者关系活动记录 + PIT多期历史追踪 (Pilot B)",
            "route_tier": "PRIMARY_ROUTE_2 (高频深市前瞻问答主线)",
            "dim01_forward_info_density": 4.9,
            "dim02_incremental_vs_structured": 4.3,
            "dim03_llm_necessity_vs_rules": 4.7,
            "dim04_csi500_coverage": 2.6,
            "dim05_exchange_balance": 1.0,
            "dim06_history_continuity": 5.0,
            "dim07_pit_reliability": 3.8,
            "dim08_anti_prepricing": 2.8,
            "dim09_selection_survivorship_clean": 3.5,
            "dim10_parse_and_text_quality": 4.2,
            "dim11_fundamental_pred_evidence": 4.4,
            "dim12_return_pred_evidence": 3.8,
            "dim13_compute_cost_efficiency": 3.6,
            "dim14_ongoing_production_stability": 4.5,
            "dim15_quant_portfolio_integration": 3.4,
            "weighted_score_100": 75.3,
            "key_empirical_evidence": "深市覆盖72-93%(96.4%跨期连续)但上交所0%; 2013-2020存在77.5% DOC/DOCX格式断层; Pilot B PIT历史在全部指标超越单篇(下2季扣非RankIC +15.93% p=0.010, H-T10-N1探索性60d控A1偏IC +20.62% p=0.003), 但存在+94.6bps披露前抢跑.",
        },
        {
            "source_id": "S2_OPERATING_EVENTS",
            "source_name": "日常经营合同/中标/投产/产销快报事件 (S2)",
            "route_tier": "BACKUP_ROUTE_1 (事件驱动补充)",
            "dim01_forward_info_density": 3.8,
            "dim02_incremental_vs_structured": 3.6,
            "dim03_llm_necessity_vs_rules": 3.5,
            "dim04_csi500_coverage": 3.4,
            "dim05_exchange_balance": 4.8,
            "dim06_history_continuity": 3.8,
            "dim07_pit_reliability": 4.7,
            "dim08_anti_prepricing": 3.5,
            "dim09_selection_survivorship_clean": 4.2,
            "dim10_parse_and_text_quality": 4.9,
            "dim11_fundamental_pred_evidence": 3.0,
            "dim12_return_pred_evidence": 2.5,
            "dim13_compute_cost_efficiency": 4.6,
            "dim14_ongoing_production_stability": 4.8,
            "dim15_quant_portfolio_integration": 3.6,
            "weighted_score_100": 78.3,
            "key_empirical_evidence": "沪深均衡(53.6% SZ / 46.4% SH), 6,799条动态CSI500事件, 99.1% PDF解析; 34.4%为无约束力框架协议, LLM适合区分绑定合同vs宣传框架, 但尚未跑专门Pilot基本面验证.",
        },
        {
            "source_id": "S5_EQUITY_INCENTIVE_KPI",
            "source_name": "开放发现B5：股权激励计划草案绑定KPI门槛 (S5)",
            "route_tier": "BACKUP_ROUTE_2 (高信念低频事件补充)",
            "dim01_forward_info_density": 4.6,
            "dim02_incremental_vs_structured": 4.0,
            "dim03_llm_necessity_vs_rules": 2.8,
            "dim04_csi500_coverage": 1.8,
            "dim05_exchange_balance": 4.4,
            "dim06_history_continuity": 3.2,
            "dim07_pit_reliability": 4.9,
            "dim08_anti_prepricing": 3.6,
            "dim09_selection_survivorship_clean": 3.8,
            "dim10_parse_and_text_quality": 5.0,
            "dim11_fundamental_pred_evidence": 3.2,
            "dim12_return_pred_evidence": 2.5,
            "dim13_compute_cost_efficiency": 4.9,
            "dim14_ongoing_production_stability": 4.7,
            "dim15_quant_portfolio_integration": 2.8,
            "weighted_score_100": 74.9,
            "key_empirical_evidence": "3,167条动态CSI500记录, 100% PDF解析, 63.75%可用低成本确定性规则直接抽出多年考核增速(中位+50%); 年均覆盖13.2%偏稀疏, 适合作为TS-T11规则+轻量LLM补充特征.",
        },
        {
            "source_id": "S4_EARNINGS_BRIEFINGS",
            "source_name": "业绩说明会文字实录 (S4)",
            "route_tier": "PROSPECTIVE_OOS_ONLY (2021+前瞻上交所补充)",
            "dim01_forward_info_density": 4.0,
            "dim02_incremental_vs_structured": 3.5,
            "dim03_llm_necessity_vs_rules": 4.2,
            "dim04_csi500_coverage": 2.5,
            "dim05_exchange_balance": 4.5,
            "dim06_history_continuity": 2.8,
            "dim07_pit_reliability": 4.6,
            "dim08_anti_prepricing": 3.8,
            "dim09_selection_survivorship_clean": 1.8,
            "dim10_parse_and_text_quality": 4.6,
            "dim11_fundamental_pred_evidence": 2.5,
            "dim12_return_pred_evidence": 2.0,
            "dim13_compute_cost_efficiency": 4.5,
            "dim14_ongoing_production_stability": 4.8,
            "dim15_quant_portfolio_integration": 3.0,
            "weighted_score_100": 70.8,
            "key_empirical_evidence": "2013-2019上交所覆盖仅15-31%且调出股仅39.9%(严重年代/幸存者偏差), 但2021年监管强制后上交所覆盖骤升至95.8% — 严禁作为历史DEV主源, 保留为2021+前瞻期上交所问答补充.",
        },
        {
            "source_id": "S6_S9_EXTERNAL_AND_SUPPLY_CHAIN",
            "source_name": "东财调研/东财研报/互动易/上证e互动/年报供应链客户图谱",
            "route_tier": "DEFERRED_OR_REJECTED (网络受阻/历史截断/匿名化)",
            "dim01_forward_info_density": 3.5,
            "dim02_incremental_vs_structured": 3.0,
            "dim03_llm_necessity_vs_rules": 3.5,
            "dim04_csi500_coverage": 1.0,
            "dim05_exchange_balance": 1.5,
            "dim06_history_continuity": 1.0,
            "dim07_pit_reliability": 1.5,
            "dim08_anti_prepricing": 2.0,
            "dim09_selection_survivorship_clean": 1.5,
            "dim10_parse_and_text_quality": 1.5,
            "dim11_fundamental_pred_evidence": 1.0,
            "dim12_return_pred_evidence": 1.0,
            "dim13_compute_cost_efficiency": 2.0,
            "dim14_ongoing_production_stability": 1.0,
            "dim15_quant_portfolio_integration": 1.0,
            "weighted_score_100": 34.7,
            "key_empirical_evidence": "东财调研2013-2021返回空(仅留近1年); 东财研报HTTP 567 WAF、互动易/e互动TLS EOF(严禁绕过); 332份真实年报前五大客户具名率仅18.98%(81%匿名/缺失), 不支持全市场供应链图谱.",
        },
    ]
    df_mat = pd.DataFrame(matrix_rows)
    df_mat.to_csv(out_dir / "t10_15dim_source_matrix.csv", index=False, encoding="utf-8-sig")

    # 2. Machine-Readable Q1-Q10 Frozen Research Decisions (Strict Enum Validation!)
    q_decisions = {
        "Q1_Data_Availability_and_PIT": {
            "question": "A股高价值前瞻性金融文本源在 2013-2021 动态中证500 样本中的真实历史可得性与 PIT 质量如何？",
            "verdict": "VERIFIED",
            "summary": "已对 1,193 只动态中证500股完成 9 年实网全量审计与 1,184 份附件解析：S3/S3b 年报/半年报 MD&A 覆盖 99.5%-99.8%（沪深均衡、0 退市偏差）；S1 巨潮 IR 记录深市覆盖 71.9%-93.0%（15,400 份，96.4% 连续）但上交所为 0%，且发现 2013-2020 年 77.5% 为 DOC/DOCX 的格式断层（已内置无损 OOXML 解析器）；S2 精准经营事件 6,799 份沪深均衡；S5 股权激励 3,167 份；东财调研 2013-2021 为空、研报与互动平台网络受阻、年报客户具名率仅 18.98%。",
        },
        "Q2_Beyond_Structured_Financials": {
            "question": "前瞻性文本是否包含尚未体现在结构化 PIT 财务数据（B0）中的增量基本面信息？",
            "verdict": "SUPPORTED",
            "summary": "在控制 B0 PIT 财务特征、市值、调研频次与行业后：Pilot C 年报 MD&A 方向性增量信号 `B4a_LLM_DirLazy_Score` 预测下季扣非净利偏 RankIC=+17.81%(p=0.034)，且使下行基本面风险 AUC 从 B0 0.7275 升至 0.7863；Pilot B 历史增强 IR `B5a` 预测下季营收偏 IC=+12.44%(p=0.029)、预测未来第 2 季扣非净利偏 IC=+13.24%(p=0.027)；Pilot A 管理层回避度 `B4d` 负向预测下季扣非净利偏 IC=-12.56%(p=0.012)。但小样本高维 Ridge 堆叠（B6）方差过大，需采用低自由度零样本或残差融合。",
        },
        "Q3_LLM_vs_Rules_TFIDF_Embeddings": {
            "question": "现代生成式 LLM 结构化提取能否超越传统规则（B1）、TF-IDF（B2）与冻结长文本 Embedding（B3）？",
            "verdict": "SUPPORTED",
            "summary": "在需要判断叙事方向与跨期对比的任务上显著超越：Pilot C 中零样本 `B4a_LLM_DirLazy_Score` 下季扣非净利 RankIC=+24.15%(WF子集+32.06%)，显著击败无向 Lazy Prices(-1.83%)、规则(-2.12%，配对差 +34.18%, p=0.011)、TF-IDF(+14.26%)、BGE-M3(+7.82%) 与 Qwen3-Emb-4B(+2.44%)；下行风险 AUC 0.7848 全面领先 B1(0.509)/B2(0.642)/B3a(0.654)/B3b(0.684)。Pilot B 下 2 季扣非净利 `B5a`(+15.93%) 显著击败 B1(-14.60%, 配对差 +25.30%, p=0.031)。单篇短窗口营收上 LLM 与强规则/Emb 差异尚不显著。",
        },
        "Q4_MultiModel_Selection_and_Cost": {
            "question": "在真实 Colab T4 算力约束下，哪一代开源 LLM 具备最优语义提取质量与性价比？",
            "verdict": "VERIFIED",
            "summary": "4 模型同题评测证实 Qwen3 代际大幅领先：`Qwen/Qwen3-8B-AWQ`（Schema 92.5%-100%、原文引用溯源 93.4%-97.5%、零矛盾、重复性 100.0%、支持完整 4096 上下文、实测仅 1.84-2.98 CU/千篇）为生产性价比最优主力；`Qwen/Qwen3-14B-AWQ` 达 100.0% JSON/Schema 与更优诚实未知率（17.2%），适合作为 L4 精标或复核裁判（2.59-2.71 CU/千篇）；`Qwen2.5-7B-AWQ`（IR Schema 42.5%、剥离历史幻觉率 55%）与 `DeepSeek-R1-Distill-7B-AWQ`（引用溯源 2.5%-30.6%、MD&A 矛盾 10%）均不达标；`InternLM3-8B-AWQ` 在 vLLM 0.36 存在兼容失败。",
        },
        "Q5_PIT_History_Value_H2": {
            "question": "在跨期动态文本场景中，引入严格 PIT 历史文档对比（Pilot B）是否优于单篇静态阅读（Pilot A）？",
            "verdict": "SUPPORTED",
            "summary": "继 TS-T09 风险公告（+5.62 AUC pts, Holm-p=0.032）之后，TS-T10 Pilot B 在同一 271-286 篇共同样本上对全部 4 项基本面指标与 20d/60d 收益实现全线点估计提升：下季营收 +14.76%->+19.22%，下季扣非净利 +5.20%->+15.25%(p=0.011)，下 2 季扣非净利 +2.47%->+15.93%(p=0.010)，探索性 20d 收益 +1.74%->+11.15%（H-T10-N1 +14.68%, p=0.016）。因样本 N≈272，单项配对差异 CI 尚宽（p=0.125-0.424），但跨两个完全独立文本领域一致同向，强烈支持进入 TS-T11 全量 DEV 检验。",
        },
        "Q6_Anti_Contamination_and_Grounding": {
            "question": "LLM 历史 DEV 抽取结果是否受预训练企业/年份记忆污染，以及是否需要人工金标复核？",
            "verdict": "SUPPORTED",
            "summary": "在 20 组 100% 零无操作反污染配对审计中，`Qwen3-8B-AWQ` 通过全部 5 项检验：企业/代码匿名化（T1）Rank 相关 r=1.0000、均值漂移 0.000；年份匿名化（T2）r=0.8660；需求极性反事实（T3）均值下移 -0.40；管理层回避反事实（T4）检出率 90.0%；剥离历史（T5）诚实拒答率 100.0%（对比 Qwen2.5-7B 仅 45%）。此外，已导出 50 篇盲评人工复核表（`t10_blind_human_review_50.csv`），最终人工金标一致性标定为 `PENDING_HUMAN_REVIEW`（辅助项）。",
        },
        "Q7_Exploratory_Stock_Returns_and_Prepricing": {
            "question": "前瞻性 LLM 信号在扣除市场提前定价、控制冻结 A1 得分与风格后，是否表现出探索性收益预测潜力？",
            "verdict": "WEAK_EVIDENCE",
            "summary": "明确界定为小样本探索性证据（严禁宣称为确认 Alpha）：在 Pilot B（N=268-289）上，自主提出的 `H-T10-N1` 历史增强非回避具体性因子（`B5d_LLM_Hist_HN1`）在 20d 超额收益达 RankIC=+14.68%(p=0.016, 控 A1 偏 IC=+10.99% p=0.069)、60d 达 +13.02%(p=0.050, 控 A1+风格+调研频次偏 IC=+20.62%, p=0.003)；但单篇 IR（Pilot A `B4a` 20d=+1.73%）与 MD&A（Pilot C `B4a` 20d=+2.92%, 60d=+4.58%, N=169）在当前小样本上尚未达显著，且 IR 披露前 10 日已存在 +94.55 bps 抢跑。",
        },
        "Q8_Portfolio_Alpha_Confirmation": {
            "question": "是否已证实前瞻性文本可在扣除换手、交易成本与风格暴露后提升 B0_Prime 组合净超额？",
            "verdict": "PENDING_DATA",
            "summary": "按 TS-T10 纪律，本阶段仅完成 1,009 篇抽样 Pilot 可行性验证，尚未完成全量 DEV（~11,668 组年报 MD&A + ~15,400 份 IR 含 DOC 转换）抽取与全周期双周组合回测，因此组合层 Alpha 尚未验证；同时 2022-2025 TEXT_CONFIRM 与 2026 数据保持 100% 严格封存。",
        },
        "Q9_T09_Remediation_and_P2_Retention": {
            "question": "TS-T09 独立评审六项遗留问题是否完全闭环，且 `P2_Title_Rules_HardExcl` 是否应继续保留？",
            "verdict": "VERIFIED",
            "summary": "六项遗留问题全部关闭并纳入回归测试：`B0_Prime` 4.99bps 漂移已精确定位至 `2021-02-01`（Rebal #129 单股投影收紧）；`P2`（6.138%, IR 1.3306, N=1,142）在 20 种子等规模随机安慰剂中 **20/20 全胜**（均值 5.320%, IR 1.1417, 经验 p=0.0476）且显著优于同行业/同市值流动性/最低 V2 匹配安慰剂；DEV 截断归因对 2022 价格 50 倍扰动逐比特不变；预测资格与未来标签已彻底解耦。`P2` 作为独立候选策略原样冻结保留。",
        },
        "Q10_Proceed_to_TS_T11_Full_DEV": {
            "question": "是否具备充分实证依据进入 TS-T11 全量 DEV 语义生产与双主线组合融合验证？",
            "verdict": "SUPPORTED",
            "summary": "强烈支持以“双主线 + 轻量补充”架构进入 TS-T11，估算全量 DEV 算力仅需 ~22-35 CU（当前剩余 46.98 CU 完全覆盖！）：(1) 主线一：全量 DEV 2013-2021 沪深均衡年报+半年报 MD&A *Directional Lazy Prices*（~11,000 对，~24 CU，先做 2016-2021 WF 约 6,500 对仅 ~15 CU）；(2) 主线二：全量 DEV 深交所 IR PIT 历史追踪（补齐 .DOC 无头转换 + 剔除企业简介模板，~6,000-8,000 条有效多期链，~18 CU）；(3) 保持 2022-2025 TEXT_CONFIRM 封存直至 TS-T11 全量 DEV 通过独立评审。",
        },
    }

    for k, v in q_decisions.items():
        assert v["verdict"] in ALLOWED_VERDICTS, f"Invalid verdict {v['verdict']} on {k}"

    payload = {
        "generated_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "branch": "ts/v3-t10-forward-looking-text",
        "git_commit_pre_final": git_sha,
        "governance": {
            "dev_period_used": "2013-2021",
            "text_confirm_2022_2025_sealed": True,
            "holdout_2026_sealed": True,
            "b0_prime_frozen": True,
            "t09_p2_candidate_preserved_untuned": True,
            "colab_cu_start": 52.72,
            "colab_cu_end": 46.98,
            "colab_cu_spent": 5.74,
            "colab_cu_cap": 12.00,
            "colab_active_assignments_end": 0,
        },
        "route_decisions": {
            "primary_route_1": "S3/S3b Annual & Semi-Annual Report MD&A Directional Lazy Prices (100% SSE+SZSE CSI 500)",
            "primary_route_2": "S1 CNINFO IR Activity Records with PIT Multi-Period History + H-T10-N1 Specificity/Evasiveness (SZSE Core, requires .DOC conversion & boilerplate stripping)",
            "backup_routes": ["S2 Operating Events (Binding Contract vs Framework)", "S5 Equity Incentive Binding KPI Hurdles (Open B5)"],
            "prospective_oos_supplement": "S4 Earnings Briefings (95.8% SSE coverage from 2021+)",
            "deferred_or_rejected": ["S6 EastMoney Surveys (2013-2021 empty)", "S7 EastMoney Research (WAF blocked)", "S8/S9 Interactive Q&A (TLS blocked)", "Annual Report Top-5 Customer Supply Chain Graph (81% anonymized)"],
            "recommended_llm_production": "Qwen/Qwen3-8B-AWQ (max_model_len=4096, max_new_tokens=768, pre-template safe truncation)",
            "recommended_llm_adjudicator": "Qwen/Qwen3-14B-AWQ (on L4 when available)",
        },
        "decisions_q1_q10": q_decisions,
    }
    (out_dir / "t10_frozen_decisions_q1_q10.json").write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    print("Saved 15-dim matrix CSV & frozen Q1-Q10 JSON successfully!", flush=True)


if __name__ == "__main__":
    main()
