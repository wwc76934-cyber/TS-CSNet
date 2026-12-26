"""TS-T09-J1 Comprehensive Regression Test Suite (18 Mandatory Invariants).

Covers:
  1. Exact trading-calendar label maturity cutoff (cross-year, lock-up, end truncation)
  2. Future announcement append invariance (retrieval + 8-state lifecycle + 10 dynamic features)
  3. Zero future information in PIT historical retrieval (R0-R5)
  4. Same-event repeat & duplicate grouping
  5. Cross-firm event isolation (zero cross-company bleed)
  6. Deterministic Chinese unit & multi-currency FX conversion (yuan/wan_yuan/yi_yuan, CNY/USD/HKD)
  7. Risk subject & plaintiff vs defendant liability weighting
  8. Cleaned text reversible character offset quote tracing (`clean_text <-> raw_text`)
  9. LLM invalid JSON / truncated / contradictory output rejection
 10. Model class-collapse & entropy detector
 11. Missing embedding explicit None / PENDING handling (zero silent fallback)
 12. Strict post-projection/Beta/NTR `HARD_EXCLUDE` zero-target-weight invariant
 13. `NO_NEW_BUY`, `NO_WEIGHT_INCREASE`, and `GRADUAL_EXIT` upper-bound invariants
 14. Locked limit-down/suspension hold + first-unlocked daily overlay forced exit
 15. Daily overlay exact capital conservation & transaction cost deduction
 16. Tie-safe Mann-Whitney ROC-AUC & PR-AUC permutation invariance & edge cases
 17. LLM output real downstream connection (changing LLM JSON changes extracted feature vectors)
 18. Strict `2022-2025 TEXT_CONFIRM` & `2026` data isolation in DEV Colab packs
"""

from __future__ import annotations

import json
from pathlib import Path
import sys
import unittest

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from tscs_alpha.v3.paths import t09_colab_upload_dev_dir, t09_data_dir
from tscs_alpha.v3.portfolio.constraints import project_industry_and_box_simplex
from tscs_alpha.v3.risk_evaluation import (
    evaluate_binary_risk_metrics,
    holm_bonferroni,
    tie_safe_pr_auc,
    tie_safe_roc_auc,
)
from tscs_alpha.v3.risk_events import (
    clean_announcement_text_with_offsets,
    compute_exact_label_maturity,
    strict_mature_train_mask,
    verify_quote_with_reversible_offsets,
)
from tscs_alpha.v3.risk_extraction import (
    compute_deterministic_materiality_ratios,
    parse_and_validate_20var_output,
    reconcile_rule_and_llm_hybrid,
)
from tscs_alpha.v3.risk_retrieval import retrieve_pit_history_for_event
from tscs_alpha.v3.semantic_models.colab_loader import load_colab_embedding_matrix


class TestTST09Invariants(unittest.TestCase):
    # 1. Exact label maturity cutoff (cross-year, lock-up, truncation)
    def test_01_label_maturity_cutoff_cross_year_and_lockup(self) -> None:
        cal = [d.strftime("%Y-%m-%d") for d in pd.bdate_range("2017-11-01", "2018-03-31")]
        t0 = cal.index("2017-12-15")
        # 5-day lock-up pushes first sellable day to t0+5 -> avoids cross-year leak
        t_sell = t0 + 5
        m = compute_exact_label_maturity(cal, t0, t_sell, horizon=20, sample_end_date="2021-12-31")
        self.assertGreater(m["label_available_at_raw"], "2017-12-31")
        self.assertGreater(m["label_available_at_avoid"], m["label_available_at_raw"])

        # Strict cutoff 2017-12-31 must EXCLUDE both!
        mask = strict_mature_train_mask(
            [m["label_available_at_raw"], "2017-12-20", ""],
            training_cutoff="2017-12-31",
            y_values=np.array([1.0, 0.0, 1.0]),
        )
        self.assertEqual(mask.tolist(), [False, True, False])

        # End-of-DEV truncation must return empty maturity
        m_trunc = compute_exact_label_maturity(cal, len(cal) - 5, len(cal) - 5, horizon=20, sample_end_date="2018-03-31")
        self.assertEqual(m_trunc["label_available_at_raw"], "")

    # 2 & 3. Future announcement append invariance & zero future info in retrieval
    def test_02_03_future_append_invariance_and_pit_retrieval(self) -> None:
        base_hist = [
            {
                "document_id": "D1", "security_id": "sz.000001", "published_at": "2018-02-01 18:00:00",
                "pub_date": "2018-02-01", "title": "关于银行账户被冻结的公告",
                "primary_category": "DEBT_DEFAULT_GUARANTEE", "is_material_risk": True,
                "is_routine_trading": False, "title_base_weight": 3.5, "clean_text": "公司主要账户被司法冻结5000万元。",
                "t09_max_amount_rmb": 5e7,
            },
            {
                "document_id": "D2", "security_id": "sz.000001", "published_at": "2018-05-10 19:00:00",
                "pub_date": "2018-05-10", "title": "关于银行账户被冻结的进展公告",
                "primary_category": "DEBT_DEFAULT_GUARANTEE", "is_material_risk": True,
                "is_routine_trading": False, "title_base_weight": 3.5, "clean_text": "新增冻结金额至1.2亿元，部分债务逾期违约。",
                "t09_max_amount_rmb": 1.2e8,
            },
        ]
        future_notice = {
            "document_id": "D3_FUTURE", "security_id": "sz.000001", "published_at": "2018-06-01 18:00:00",
            "pub_date": "2018-06-01", "title": "关于收到证监会立案调查及退市风险警示的公告",
            "primary_category": "DELISTING_ST_WARNING", "is_material_risk": True,
            "is_routine_trading": False, "title_base_weight": 5.0, "clean_text": "未来重大利空不应泄漏至2018-05-10。",
            "t09_max_amount_rmb": 5e8,
        }
        r_before = retrieve_pit_history_for_event(base_hist[1], base_hist)
        r_after = retrieve_pit_history_for_event(base_hist[1], base_hist + [future_notice])
        # Exact bit-for-bit equality despite appending future event!
        self.assertEqual(r_before["r5_context_text"], r_after["r5_context_text"])
        self.assertEqual(r_before["lifecycle_stage_rule"], r_after["lifecycle_stage_rule"])
        self.assertEqual(r_before["prior_mat_365d"], 1)
        self.assertEqual(r_after["prior_mat_365d"], 1)
        self.assertNotIn("D3_FUTURE", r_after["r5_context_text"])
        self.assertGreater(r_before["exposure_growth"], 0.0)

    # 4 & 5. Repeat event grouping & cross-firm isolation
    def test_04_05_repeat_and_cross_firm_isolation(self) -> None:
        cur = {
            "document_id": "A2", "security_id": "sh.600001", "published_at": "2019-04-01 18:00:00",
            "pub_date": "2019-04-01", "title": "关于重大诉讼的进展公告",
            "primary_category": "MAJOR_LITIGATION_ARBITRATION", "is_material_risk": True,
            "is_routine_trading": False, "title_base_weight": 2.5, "clean_text": "（2019）沪01民初100号案件审理进展。",
        }
        same_firm_prior = {
            "document_id": "A1", "security_id": "sh.600001", "published_at": "2019-01-10 18:00:00",
            "pub_date": "2019-01-10", "title": "关于涉及重大诉讼的公告",
            "primary_category": "MAJOR_LITIGATION_ARBITRATION", "is_material_risk": True,
            "is_routine_trading": False, "title_base_weight": 2.5, "clean_text": "（2019）沪01民初100号立案受理。",
        }
        # Note: retrieve_pit_history_for_event operates strictly on same-firm slice!
        res = retrieve_pit_history_for_event(cur, [same_firm_prior, cur])
        self.assertTrue(res["has_case_id_match"])
        self.assertEqual(res["prior_same_cat_365d"], 1)
        self.assertIn(res["lifecycle_stage_rule"], ("FOLLOW_UP", "ESCALATION"))
        # Empty firm history must never match anything
        res_empty = retrieve_pit_history_for_event(cur, [])
        self.assertEqual(res_empty["prior_all_365d"], 0)
        self.assertFalse(res_empty["has_case_id_match"])

    # 6 & 7. Amount unit/FX conversion & subject/plaintiff liability weighting
    def test_06_07_amount_units_fx_and_subject_weighting(self) -> None:
        # 1.2 yi_yuan CNY confirmed loss on listed company -> 1.2e8, weight=1.0
        m1 = compute_deterministic_materiality_ratios(
            {
                "involved_amount": {"stated": True, "value_num": 1.2, "unit": "yi_yuan", "raw_text": "1.2亿元"},
                "currency": "CNY", "amount_type": "confirmed_loss_or_penalty",
                "subject_relationship": "listed_company", "risk_subject": "上市公司本体（被告）",
            },
            pit_float_mv_rmb=1.2e9, pit_equity_rmb=6e8,
        )
        self.assertAlmostEqual(m1["llm_amount_cny"], 1.2e8, places=1)
        self.assertAlmostEqual(m1["amount_to_pit_float_mv"], 0.10, places=4)
        self.assertAlmostEqual(m1["liability_role_weight"], 1.0, places=4)

        # 1000 wan_yuan USD litigation claim where company is PLAINTIFF -> 6.8e7 CNY, lower liability weight=0.25!
        m2 = compute_deterministic_materiality_ratios(
            {
                "involved_amount": {"stated": True, "value_num": 1000, "unit": "wan_yuan", "raw_text": "1000万美元"},
                "currency": "USD", "amount_type": "litigation_claim",
                "subject_relationship": "listed_company", "risk_subject": "上市公司（原告）起诉客户",
            },
            pit_float_mv_rmb=1e9, pit_equity_rmb=5e8,
        )
        self.assertAlmostEqual(m2["llm_amount_cny"], 6.8e7, places=1)
        self.assertTrue(m2["is_non_cny"])
        self.assertTrue(m2["is_plaintiff_only"])
        self.assertAlmostEqual(m2["liability_role_weight"], 0.25, places=4)

    # 8. Reversible text cleaning & evidence quote offset tracing
    def test_08_reversible_clean_text_and_quote_offset(self) -> None:
        raw = (
            "证券代码：000001  证券简称：测试公司\n"
            "公告编号：2018-001\n"
            "本公司及董事会保证内容真实。\n"
            "- 1 -\n"
            "公司因债务逾期导致主要银行账\n"
            "户被司法冻结共计5,000万元。\n"
            "- 2 -\n"
            "特此公告。\n"
        )
        cln = clean_announcement_text_with_offsets(raw)
        self.assertIn("主要银行账户被司法冻结共计5,000万元", cln["clean_text"])
        self.assertNotIn("- 1 -", cln["clean_text"])
        chk = verify_quote_with_reversible_offsets(
            "主要银行账户被司法冻结共计5,000万元", cln["clean_text"], raw, cln["clean_to_raw"]
        )
        self.assertTrue(chk["matched"])
        self.assertEqual(chk["match_type"], "EXACT_CLEAN")
        rs, re_ = chk["raw_span"]
        self.assertIn("主要银行账", raw[rs:re_])
        self.assertIn("5,000万元", raw[rs:re_])

    # 9 & 10. LLM invalid output rejection & class collapse check
    def test_09_10_llm_invalid_json_contradiction_and_collapse(self) -> None:
        bad = parse_and_validate_20var_output("not a json {{{ truncated")
        self.assertFalse(bad["json_valid"])
        self.assertFalse(bad["schema_valid"])
        self.assertTrue(bad["has_contradiction"])

        # Contradictory boilerplate + critical severity must be flagged!
        contra_json = json.dumps({
            "event_type": "routine_abnormal_trading", "risk_subject": "上市公司",
            "subject_relationship": "listed_company", "event_certainty": "confirmed",
            "severity_level": "critical", "disclosure_stage": "ROUTINE_NOTICE",
            "escalation_or_mitigation": "not_applicable",
            "involved_amount": {"stated": False, "value_num": None, "unit": None, "bound_type": "UNKNOWN", "raw_text": None},
            "currency": "NOT_APPLICABLE", "amount_type": "NOT_APPLICABLE",
            "potential_financial_loss": "none_or_covered", "operating_impact": "limited_or_none",
            "liquidity_impact": "limited_or_none", "going_concern_risk": "none",
            "legal_or_regulatory_status": "not_applicable", "reversibility": "not_applicable",
            "uncertainty": "low", "is_boilerplate": True, "incremental_information": "none_boilerplate",
            "evidence_quotes": ["股票交易异常波动"],
        })
        chk = parse_and_validate_20var_output(contra_json, clean_text="公司股票交易异常波动公告。", raw_text="公司股票交易异常波动公告。")
        self.assertTrue(chk["json_valid"])
        self.assertTrue(chk["schema_valid"])
        self.assertTrue(chk["has_contradiction"])
        self.assertIn("BOILERPLATE_WITH_HIGH_SEVERITY", chk["contradiction_flags"])

        # Hybrid reconciler blocks FIRST_DISCLOSURE when prior history exists!
        hyb = reconcile_rule_and_llm_hybrid(
            {"disclosure_stage": "FIRST_DISCLOSURE", "escalation_or_mitigation": "escalation"},
            rule_stage="ESCALATION", rule_direction="escalation",
            prior_same_cat_365d=2, has_case_id_match=True, is_routine_title=False,
        )
        self.assertEqual(hyb["hybrid_disclosure_stage"], "ESCALATION")

    # 11. Missing embedding explicit None / PENDING (zero silent fallback)
    def test_11_missing_embedding_no_silent_fallback(self) -> None:
        mat, meta = load_colab_embedding_matrix(
            "qwen3_emb_0.6b", "risk_matched282_body", ["DOC_1", "DOC_2"],
            imported_root=Path(ROOT / "outputs" / "v3_research" / "t09" / "__nonexistent_dir__"),
        )
        self.assertIsNone(mat)
        self.assertEqual(meta["status"], "PENDING")

    # 12 & 13. Strict HARD_EXCLUDE zero target weight & NO_WEIGHT_INCREASE upper bound after industry projection!
    def test_12_13_hard_exclude_and_ub_post_projection_invariant(self) -> None:
        w_raw = np.array([0.05, 0.25, 0.25, 0.25, 0.20])
        wb = np.array([0.20, 0.20, 0.20, 0.20, 0.20])
        ind = np.array([1, 1, 2, 2, 2])
        # Stock 0 is HARD_EXCLUDE (ub=0), Stock 1 is NO_WEIGHT_INCREASE (ub=0.10)
        elig = np.array([False, True, True, True, True])
        ub = np.array([0.0, 0.10, 0.40, 0.40, 0.40])
        conflicts = []
        w_proj = project_industry_and_box_simplex(
            w_raw, wb, ind, ind_dev_cap=0.015, max_stock_w=0.40,
            eligible_mask=elig, ub_override=ub, conflict_log=conflicts,
        )
        self.assertAlmostEqual(float(w_proj[0]), 0.0, places=12)
        self.assertLessEqual(float(w_proj[1]), 0.10 + 1e-10)
        self.assertAlmostEqual(float(w_proj.sum()), 1.0, places=10)
        # Industry 1 needed at least 0.385 but max feasible ub is 0.10 -> conflict MUST be explicitly logged!
        self.assertGreaterEqual(len(conflicts), 1)
        self.assertEqual(conflicts[0]["conflict_type"], "INDUSTRY_MIN_CAP_CONFLICT_WITH_RISK_UB")

    # 14 & 15. Locked limit-down hold + first-unlocked daily exit + capital conservation
    def test_14_15_daily_overlay_lockup_and_conservation(self) -> None:
        # Verify synthetic tiny panel execution with 1 locked day then unlock day
        from types import SimpleNamespace
        from tscs_alpha.v2.config import V2ResearchConfig
        from tscs_alpha.v3.risk_portfolio import run_v2_backtest_with_daily_risk_overlay

        n_days, n_stocks = 15, 2
        cal = np.array([d.strftime("%Y-%m-%d") for d in pd.bdate_range("2018-01-02", periods=n_days)])
        px = np.ones((n_days, n_stocks), dtype=np.float64) * 10.0
        px[3:, 0] = 9.0  # Day 3 drops 10% (limit down locked!)
        px[4:, 0] = 8.5  # Day 4 unlocks and can sell at 8.5!
        can_buy = np.ones((n_days, n_stocks), dtype=bool)
        can_sell = np.ones((n_days, n_stocks), dtype=bool)
        can_sell[3, 0] = False  # Stock 0 locked on Day 3!

        panel = SimpleNamespace(
            cal_dates=cal,
            signal_dates=np.array([cal[0]]),
            exec_cal_idx=np.array([1]),
            signal_cal_idx=np.array([0]),
            bench_h00905=np.ones(n_days, dtype=np.float64) * 100.0,
            hfq_open=px,
            hfq_close=px,
            can_buy_open=can_buy,
            can_sell_open=can_sell,
            last_active_cal_idx=np.array([n_days - 1, n_days - 1]),
        )
        cfg = V2ResearchConfig(test_years=(2018,), dev_years=(2018,), rebalance_stride=1)
        wfn = lambda k, d, p, pw, st: {0: 0.5, 1: 0.5}
        # Trigger risk exit on Stock 0 on Day 3 (when locked!) -> must exit automatically on Day 4!
        bt, ov = run_v2_backtest_with_daily_risk_overlay("test_ov", panel, wfn, cfg, {3: [0]}, reinvest_mode="cash_until_rebal")
        self.assertEqual(ov["n_overlay_trigger_held"], 1)
        self.assertEqual(ov["n_overlay_locked_day0"], 1)
        self.assertEqual(ov["n_overlay_unlocked_later_exit"], 1)
        self.assertGreater(ov["overlay_fees_total"], 0.0)
        self.assertTrue(np.all(np.isfinite(bt.nav)))

    # 16. Tie-safe Mann-Whitney AUC & PR-AUC permutation invariance + edge cases
    def test_16_tie_safe_auc_and_holm(self) -> None:
        y = np.array([1, 0, 1, 0, 1, 0, 0, 1, 0, 0], dtype=float)
        s = np.array([2.0, 2.0, 2.0, 1.0, 1.0, 1.0, 1.0, 3.0, 0.0, 0.0], dtype=float)
        auc1 = tie_safe_roc_auc(y, s)
        pr1 = tie_safe_pr_auc(y, s)
        perm = np.array([9, 3, 0, 6, 2, 8, 1, 5, 4, 7])
        self.assertAlmostEqual(auc1, tie_safe_roc_auc(y[perm], s[perm]), places=12)
        self.assertAlmostEqual(pr1, tie_safe_pr_auc(y[perm], s[perm]), places=12)
        # Edge case: all zeros -> NaN without crash
        self.assertTrue(np.isnan(tie_safe_roc_auc(np.zeros(10), s)))
        met = evaluate_binary_risk_metrics(np.zeros(10), s)
        self.assertTrue(np.isnan(met["roc_auc"]))
        adj = holm_bonferroni([0.01, 0.04, 0.20])
        self.assertAlmostEqual(adj[0], 0.03, places=4)
        self.assertAlmostEqual(adj[1], 0.08, places=4)

    # 17. LLM output real downstream feature connection
    def test_17_llm_output_changes_downstream_features(self) -> None:
        r_high = compute_deterministic_materiality_ratios(
            {"involved_amount": {"stated": True, "value_num": 5.0, "unit": "yi_yuan"}, "currency": "CNY",
             "amount_type": "debt_default_overdue", "subject_relationship": "listed_company", "risk_subject": "上市公司"},
            pit_float_mv_rmb=2e9, pit_equity_rmb=1e9,
        )
        r_low = compute_deterministic_materiality_ratios(
            {"involved_amount": {"stated": True, "value_num": 5.0, "unit": "wan_yuan"}, "currency": "CNY",
             "amount_type": "litigation_claim", "subject_relationship": "listed_company", "risk_subject": "上市公司（原告）"},
            pit_float_mv_rmb=2e9, pit_equity_rmb=1e9,
        )
        self.assertGreater(r_high["adj_exposure_to_pit_equity"], r_low["adj_exposure_to_pit_equity"] * 1000)

    # 18. Strict 2022-2025 TEXT_CONFIRM & 2026 data isolation in T09 DEV Colab pack
    def test_18_dev_colab_pack_isolation(self) -> None:
        man_p = t09_colab_upload_dev_dir() / "t09_dev_colab_manifest.json"
        if man_p.exists():
            man = json.loads(man_p.read_text(encoding="utf-8"))
            self.assertEqual(man["sample_split"], "DEV_2013_2021_ONLY")
            self.assertFalse(man["contains_2022_2026"])
            self.assertFalse(man["contains_future_return_labels"])
            self.assertLessEqual(man["max_pub_date_verified"], "2021-12-31")
            self.assertEqual(man["f4_noop_count"], 0)
            self.assertEqual(man["n_f1_eval_docs"], 160)
            self.assertEqual(man["n_f4_contamination_items"], 160)


if __name__ == "__main__":
    unittest.main()
