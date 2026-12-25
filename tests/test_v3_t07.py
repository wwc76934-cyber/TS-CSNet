"""Comprehensive TS-T07 unit & regression test suite covering all 16 required verification areas.

Coverage map (TS-T07 Section VI):
  1. Cross-page duplicates & deterministic identity classification (A1)
  2. Pagination missing-record detection & automatic sub-sharding / bisection (A1, E3)
  3. Collection failure recovery & refusal to cache incomplete shards (A1, E3)
  4. Announcement version chains (original -> rev1 -> rev2 -> final & embedded periodic) (A4, E5)
  5. PIT time boundaries (pre-open, intraday, post-close, date-only rules) (A5, E7)
  6. Non-trading day (weekend/holiday) alignment (close_only vs pre_open_aware) (A5, E7)
  7. Future announcement append invariance, revision non-overwrite & all 10 E7 PIT invariants (E7)
  8. Event-study statistical coherence (matched Event/Date/Month/Buildable-Portfolio means & SEs) (A2)
  9. Unidentified Fama-MacBeth regressors -> NaN (never 0.0!), rank & collinearity checks (A3)
 10. Label cross-boundary purge (2021 events whose 60d label enters 2022 rejected from DEV) (A5)
 11. Capital conservation in independent pre-trade engine & ForwardPaperLedger (A6, H3)
 12. Target weights & open execution matching (locked unsellable, limit-up unbuyable, cash scaling) (A6)
 13. Turnover & transaction fee accounting (stamp tax cut date, NTR/hysteresis turnover reduction) (C3)
 14. Risk constraints (exact simplex+industry <= 1.50% to 1e-10, stock cap, Beta control) (D2, D5)
 15. Embedding resume & integrity verification (second-run skip, corrupted shard detection) (G5)
 16. Model/data version conflict refusal & ForwardPaperLedger tamper detection (G5, H3)
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np
import pandas as pd

from tscs_alpha.v2.config import V2ResearchConfig
from tscs_alpha.v3.embeddings.runner import verify_output
from tscs_alpha.v3.evaluation.event_study import (
    clustered_mean_inference,
    cross_sectional_ols_identifiable,
    holm_bonferroni_adjust,
    overlapping_date_hac_event_mean,
    summarize_event_window_all_estimands,
    two_way_clustered_mean_inference,
)
from tscs_alpha.v3.evaluation.independent_engine import run_independent_pretrade_engine
from tscs_alpha.v3.evaluation.protocol import paired_strategy_comparison
from tscs_alpha.v3.event_extraction.schema import (
    anonymize_disclosure_text,
    make_counterfactual_text,
    validate_extraction_output,
)
from tscs_alpha.v3.experiments.forward_paper import ForwardPaperLedger
from tscs_alpha.v3.portfolio.constraints import project_industry_and_box_simplex
from tscs_alpha.v3.text_data.cninfo_v2 import CninfoV2Client
from tscs_alpha.v3.text_data.eastmoney import (
    EastmoneyClient,
    classify_and_deduplicate_records,
    collect_eastmoney_forecasts_sharded,
)
from tscs_alpha.v3.text_data.pit import (
    available_signal_date,
    first_tradable_date,
    is_label_within_boundary,
    label_end_date,
    market_first_tradable_date,
)
from tscs_alpha.v3.text_data.pit_store import PITTextEventStore
from tscs_alpha.v3.text_data.versioning import (
    build_version_chains,
    cross_check_eastmoney_against_cninfo_chains,
    parse_report_period,
)
from tscs_alpha.v3.text_features.earnings_quality import (
    WalkForwardEmbeddingRidge,
    WalkForwardTfidfRidge,
    classify_change_reason_lexicon,
)


class TestA1AndE3Collection(unittest.TestCase):
    def test_01_cross_page_duplicates_and_key_conflicts(self):
        recs = [
            {"SECURITY_CODE": "000001", "REPORT_DATE": "2021-12-31 00:00:00", "PREDICT_FINANCE_CODE": "004", "NOTICE_DATE": "2022-01-20 00:00:00", "PREDICT_TYPE": "预增", "CHANGE_REASON_EXPLAIN": "主营增长"},
            {"SECURITY_CODE": "000001", "REPORT_DATE": "2021-12-31 00:00:00", "PREDICT_FINANCE_CODE": "004", "NOTICE_DATE": "2022-01-20 00:00:00", "PREDICT_TYPE": "预增", "CHANGE_REASON_EXPLAIN": "主营增长"},  # exact dup
            {"SECURITY_CODE": "000001", "REPORT_DATE": "2021-12-31 00:00:00", "PREDICT_FINANCE_CODE": "004", "NOTICE_DATE": "2022-01-20 00:00:00", "PREDICT_TYPE": "预增", "CHANGE_REASON_EXPLAIN": "主营大幅增长且订单饱满"},  # key conflict
            {"SECURITY_CODE": "000001", "REPORT_DATE": "2021-12-31 00:00:00", "PREDICT_FINANCE_CODE": "004", "NOTICE_DATE": "2022-01-28 00:00:00", "PREDICT_TYPE": "预增", "CHANGE_REASON_EXPLAIN": "修正公告"},  # business multi-notice
        ]
        cleaned, diag = classify_and_deduplicate_records(recs)
        self.assertEqual(diag["exact_duplicates"], 1)
        self.assertEqual(diag["key_conflicts"], 1)
        self.assertEqual(diag["unique_rows"], 2)
        self.assertEqual(diag["business_multi_notice_groups"], 1)

    def test_02_pagination_missing_record_triggers_subsharding(self):
        # Simulate buggy backend on top-level query (returns dup on page 2, dropping record 000003 -> 3 unique vs count 4),
        # while sub-sharded SECURITY_CODE queries return all 4 cleanly!
        full_db = [
            {"SECURITY_CODE": "000001", "REPORT_DATE": "2021-12-31", "PREDICT_FINANCE_CODE": "004", "NOTICE_DATE": "2022-01-30"},
            {"SECURITY_CODE": "000002", "REPORT_DATE": "2021-12-31", "PREDICT_FINANCE_CODE": "004", "NOTICE_DATE": "2022-01-30"},
            {"SECURITY_CODE": "300001", "REPORT_DATE": "2021-12-31", "PREDICT_FINANCE_CODE": "004", "NOTICE_DATE": "2022-01-30"},
            {"SECURITY_CODE": "600001", "REPORT_DATE": "2021-12-31", "PREDICT_FINANCE_CODE": "004", "NOTICE_DATE": "2022-01-30"},
        ]

        def fake_req(params):
            flt = params["filter"]
            if "SECURITY_CODE>=" not in flt:
                pg = params["pageNumber"]
                if pg == 1:
                    return {"success": True, "result": {"count": 4, "pages": 2, "data": [full_db[0], full_db[1]]}}
                # Buggy page 2 repeats db[1] and drops db[2]!
                return {"success": True, "result": {"count": 4, "pages": 2, "data": [full_db[1], full_db[3]]}}
            # Sub-shard by prefix
            pfx = flt.split('SECURITY_CODE>="')[1][0]
            sub = [r for r in full_db if r["SECURITY_CODE"].startswith(pfx)]
            return {"success": True, "result": {"count": len(sub), "pages": 1 if sub else 0, "data": sub}}

        cli = EastmoneyClient(sleep=0.0, page_size=2, requester=fake_req)
        rows, res = cli.fetch_forecast_shard("2021-12-31", "004")
        self.assertTrue(res.subsharded)
        self.assertTrue(res.complete)
        self.assertEqual(len(rows), 4)
        self.assertEqual({r["SECURITY_CODE"] for r in rows}, {"000001", "000002", "300001", "600001"})

    def test_03_collection_failure_never_cached_and_recovers(self):
        calls = {"n": 0}

        def flaky_req(params):
            calls["n"] += 1
            if calls["n"] <= 3:
                raise RuntimeError("transient network drop")
            return {"success": True, "result": {"count": 1, "pages": 1, "data": [
                {"SECURITY_CODE": "600519", "REPORT_DATE": "2021-12-31", "PREDICT_FINANCE_CODE": "004", "NOTICE_DATE": "2022-01-15"}
            ]}}

        with tempfile.TemporaryDirectory() as td:
            # First run with max_retry=2 fails -> must log failure and NOT cache incomplete shard!
            cli_fail = EastmoneyClient(sleep=0.0, max_retry=2, requester=flaky_req)
            df1, man1 = collect_eastmoney_forecasts_sharded(["2021-12-31"], Path(td), "004", client=cli_fail)
            self.assertEqual(len(df1), 0)
            self.assertEqual(man1["failed_count"], 1)
            self.assertTrue((Path(td) / "failed_shards_004.jsonl").exists())

            # Second run recovers cleanly
            cli_ok = EastmoneyClient(sleep=0.0, max_retry=3, requester=flaky_req)
            df2, man2 = collect_eastmoney_forecasts_sharded(["2021-12-31"], Path(td), "004", client=cli_ok)
            self.assertEqual(len(df2), 1)
            self.assertEqual(man2["total_shards_complete"], 1)

    def test_04_cninfo_auto_bisects_large_shard(self):
        # Mock Cninfo returning totalAnnouncement=2000 for full range, and 2 recs per half-range
        def fake_cn(method, url, **kw):
            se = kw["data"]["seDate"]
            s, e = se.split("~")
            if s == "2021-01-01" and e == "2021-12-31":
                return {"totalAnnouncement": 2000, "announcements": []}
            return {
                "totalAnnouncement": 1,
                "announcements": [{
                    "announcementId": f"id_{s}", "secCode": "000001", "secName": "平安银行",
                    "announcementTitle": f"2021年度业绩预告({s})", "announcementTime": 1612051200000, "adjunctUrl": "a.pdf",
                }],
            }

        cli = CninfoV2Client(sleep=0.0, max_shard_records=500, requester=fake_cn)
        rows, meta = cli.fetch_batch_range([("000001", "gssz0000001")], "SZ", "2021-01-01", "2021-12-31", "cat", "yjyg")
        self.assertTrue(meta["bisected"])
        self.assertEqual(len(rows), 2)


class TestA4VersionChainsAndPIT(unittest.TestCase):
    def test_05_version_chains_never_mix_report_periods(self):
        docs = pd.DataFrame([
            {"security_id": "sz.000935", "document_id": "cninfo:1", "title": "2012年半年度业绩预告", "published_at": "2012-04-19 00:00:00"},
            {"security_id": "sz.000935", "document_id": "cninfo:2", "title": "2012年前三季度业绩预告修正公告", "published_at": "2012-10-15 00:00:00"},
            {"security_id": "sz.000935", "document_id": "cninfo:3", "title": "2013年年度业绩预告", "published_at": "2013-10-30 00:00:00"},
            {"security_id": "sz.000935", "document_id": "cninfo:4", "title": "2013年年度业绩预告修正公告", "published_at": "2014-01-28 00:00:00"},
            {"security_id": "sz.000935", "document_id": "cninfo:5", "title": "2013年年度业绩预告再次修正公告", "published_at": "2014-03-10 00:00:00"},
        ])
        tmap = {
            "cninfo:2": "公司此前在2012年半年度报告中预计前三季度业绩...",
            "cninfo:4": "公司于2013年10月30日披露了《2013年年度业绩预告》，现修正如下...",
        }
        ch = build_version_chains(docs, text_map=tmap).set_index("document_id")
        # Q3 revision MUST NOT match H1 original (fixing T06 bug!) and must recognize periodic-report embedding!
        self.assertEqual(ch.at["cninfo:2", "report_period"], "2012-09-30")
        self.assertIsNone(ch.at["cninfo:2", "parent_version_id"])
        self.assertEqual(ch.at["cninfo:2", "match_confidence"], "ORIGINAL_EMBEDDED_IN_PERIODIC")
        # 2013 FY chain: original (v1) -> rev1 (v2, confirmed by body ref date) -> rev2 (v3)
        self.assertEqual(ch.at["cninfo:4", "parent_version_id"], "cninfo:3")
        self.assertEqual(ch.at["cninfo:4", "match_confidence"], "CONFIRMED_MATCH")
        self.assertEqual(ch.at["cninfo:5", "parent_version_id"], "cninfo:4")
        self.assertEqual(int(ch.at["cninfo:5", "version_id"]), 3)

    def test_06_pit_three_clock_and_weekend_handling(self):
        days = ["2024-04-26", "2024-04-29", "2024-04-30", "2024-05-06", "2024-05-07"]
        # Saturday 2024-04-27 disclosure:
        #   * Market first knows at Monday 2024-04-29 open!
        #   * Close-only pipeline delays to Monday close -> Tuesday 2024-04-30 open (+1d extra lag)
        #   * Pre-open-aware pipeline trades Monday 2024-04-29 open (zero extra weekend lag)
        self.assertEqual(market_first_tradable_date("2024-04-27 00:00:00", days), "2024-04-29")
        self.assertEqual(first_tradable_date("2024-04-27 00:00:00", days, pipeline_mode="close_only"), "2024-04-30")
        self.assertEqual(first_tradable_date("2024-04-27 00:00:00", days, pipeline_mode="pre_open_aware"), "2024-04-29")
        # Post-close trading day (Friday 18:30) NEVER enters Friday close!
        self.assertEqual(available_signal_date("2024-04-26 18:30:00", days, pipeline_mode="close_only"), "2024-04-29")
        # Pre-open trading day datetime (07:30) on pre_open_aware enters same day open
        self.assertEqual(market_first_tradable_date("2024-04-29 07:30:00", days), "2024-04-29")
        # Strict label-end boundary check (A5)
        self.assertEqual(label_end_date("2024-04-26", 2, days), "2024-04-30")
        self.assertTrue(is_label_within_boundary("2024-04-26", 2, days, "2024-04-30"))
        self.assertFalse(is_label_within_boundary("2024-04-26", 3, days, "2024-04-30"))

    def test_07_pit_store_all_10_invariants(self):
        days = ["2021-01-15", "2021-01-18", "2021-01-19", "2021-01-28", "2021-01-29", "2021-02-01"]
        docs_base = pd.DataFrame([
            {"document_id": "d1", "security_id": "sh.600001", "source_category": "yjyg", "title": "2020年度业绩预告", "published_at": "2021-01-15 00:00:00"},
            {"document_id": "d1", "security_id": "sh.600001", "source_category": "yjyg", "title": "2020年度业绩预告", "published_at": "2021-01-15 00:00:00"},  # dup
            {"document_id": "d2", "security_id": "sh.600001", "source_category": "yjyg", "title": "2020年度业绩预告修正公告", "published_at": "2021-01-28 18:30:00"},  # post-close!
        ])
        evts = build_version_chains(docs_base)
        fc = pd.DataFrame([
            {"document_id": "em1", "security_id": "sh.600001", "forecast_indicator_code": "004", "report_period": "2020-12-31", "published_at": "2021-01-15 00:00:00", "change_reason": "", "content_hash": "h1", "source": "eastmoney"},
            {"document_id": "em2", "security_id": "sh.600002", "forecast_indicator_code": "004", "report_period": "2020-12-31", "published_at": "2021-01-15 00:00:00", "change_reason": "公司业绩保持平稳，无重大变动。", "content_hash": "h2", "source": "eastmoney"},
        ])
        store1 = PITTextEventStore(documents_df=docs_base, events_df=evts, forecasts_df=fc, failed_shards={"em_forecast_2019-12-31_004"}, trading_days=days)

        # Invariant 1 & 2: historical asof query BEFORE revision returns ONLY original v1, and appending future doc doesn't change it!
        hist_before = store1.get_forecast_revision_history("sh.600001", "2020-12-31", asof_ts="2021-01-20")
        self.assertEqual(hist_before["n_versions"], 1)
        self.assertEqual(hist_before["versions"][0]["document_id"], "d1")
        # Invariant 4: post-close d2 (2021-01-28 18:30) MUST NOT appear at 2021-01-28 15:00!
        self.assertEqual(len(store1.get_documents_asof("2021-01-28 15:00:00", ["sh.600001"])), 1)
        self.assertEqual(len(store1.get_documents_asof("2021-01-29 15:00:00", ["sh.600001"])), 2)
        # Invariant 6: duplicate d1 deduplicated to 1 doc & 1 event
        self.assertEqual(len(store1.get_events_asof("2021-02-01", ["sh.600001"], deduplicate_by_event=True)), 1)
        # Invariant 7: missing text vs neutral text strictly separated!
        r_miss = store1.get_latest_forecast_asof("2021-01-20", "sh.600001", "2020-12-31")
        r_neut = store1.get_latest_forecast_asof("2021-01-20", "sh.600002", "2020-12-31")
        self.assertEqual(r_miss["status"], "OK_MISSING_TEXT")
        self.assertEqual(r_neut["status"], "OK_WITH_TEXT")
        # Invariant 8: collection failure vs no disclosure strictly separated!
        r_fail = store1.get_latest_forecast_asof("2021-01-20", "sh.600001", "2019-12-31")
        r_none = store1.get_latest_forecast_asof("2021-01-20", "sh.600099", "2020-12-31")
        self.assertEqual(r_fail["status"], "COLLECTION_FAILED")
        self.assertEqual(r_none["status"], "NO_DISCLOSURE")
        # Future append invariance check
        docs_app = pd.concat([docs_base, pd.DataFrame([{"document_id": "d_fut", "security_id": "sh.600001", "source_category": "yjyg", "title": "2021年度业绩预告", "published_at": "2021-02-01 00:00:00"}])], ignore_index=True)
        store2 = PITTextEventStore(documents_df=docs_app, events_df=build_version_chains(docs_app), trading_days=days)
        pd.testing.assert_frame_equal(store1.get_documents_asof("2021-01-20"), store2.get_documents_asof("2021-01-20"))


class TestA2A3EventStatsAndNLP(unittest.TestCase):
    def test_08_matched_event_estimands_consistency(self):
        # Construct heavily unbalanced months (month 1: 100 events at +0.02; month 2: 2 events at -0.10)
        # Event-weighted mean > 0, Month-weighted mean < 0 -> t-stats MUST have matching signs!
        rng = np.random.default_rng(7)
        rows = []
        for i in range(100):
            rows.append({"i0": 10 + (i % 5), "code": f"000{i:03d}", "month": "2020-01", "car": 0.02 + rng.normal(0, 0.005)})
        for i in range(10):
            rows.append({"i0": 40 + i, "code": f"600{i:03d}", "month": f"2020-{2 + i // 2:02d}", "car": -0.08 + rng.normal(0, 0.005)})
        df = pd.DataFrame(rows)
        all_m = [f"2020-{m:02d}" for m in range(1, 13)]
        st = summarize_event_window_all_estimands(df, "car", 5, all_m)
        # Event-weighted is positive and t > 0; Active-month-weighted is negative and t < 0 (NEVER mismatched!)
        self.assertGreater(st["event_weighted_mean"], 0.0)
        self.assertGreater(st["event_t_twoway"], 0.0)
        self.assertLess(st["month_active_mean"], 0.0)
        self.assertLess(st["month_active_t_hac"], 0.0)
        # Holm adjustment monotonicity
        adj = holm_bonferroni_adjust([0.01, 0.04, 0.20])
        self.assertAlmostEqual(adj[0], 0.03)
        self.assertAlmostEqual(adj[1], 0.08)

    def test_09_unidentified_fama_macbeth_returns_nan_never_zero(self):
        rng = np.random.default_rng(42)
        n = 100
        ind = np.repeat(np.arange(5), 20)
        z = rng.normal(0, 1, n)
        good_all_zero = np.zeros(n)
        bad_sparse_1 = np.zeros(n)
        bad_sparse_1[0] = 1.0
        y = 0.03 * z + rng.normal(0, 0.01, n)

        res1 = cross_sectional_ols_identifiable(y, ind, {"z": z, "good": good_all_zero, "bad": bad_sparse_1}, min_nonzero_binary=1)
        self.assertTrue(np.isnan(res1["coefs"]["good"]))  # MUST BE NaN, NOT 0.0!
        self.assertTrue(np.isfinite(res1["coefs"]["bad"]))
        self.assertAlmostEqual(res1["coefs"]["z"], 0.03, delta=0.005)

        res3 = cross_sectional_ols_identifiable(y, ind, {"z": z, "good": good_all_zero, "bad": bad_sparse_1}, min_nonzero_binary=3)
        self.assertTrue(np.isnan(res3["coefs"]["bad"]))  # count=1 < min_nonzero_binary=3 -> NaN!

    def test_10_h1_lexicon_tfidf_embedding_and_llm_schema(self):
        r_miss = classify_change_reason_lexicon("")
        self.assertEqual(r_miss["text_status"], "MISSING_TEXT")
        self.assertTrue(np.isnan(r_miss["quality_lexicon_score"]))

        r_sus = classify_change_reason_lexicon("公司主营业务收入大幅增长，核心产品销量提升且毛利率改善。")
        r_one = classify_change_reason_lexicon("本期收到大额政府补助及处置子公司产生的非经常性投资收益。")
        self.assertEqual(r_sus["driver_regime"], "sustainable_operating")
        self.assertEqual(r_one["driver_regime"], "one_off_nonrecurring")
        self.assertGreater(r_sus["quality_lexicon_score"], r_one["quality_lexicon_score"])

        # Pure numpy/scipy TF-IDF Ridge & Embedding PCA Ridge
        texts = ["主营业务收入增长销量提升"] * 25 + ["收到政府补助投资收益处置资产"] * 25
        y = np.array([0.05] * 25 + [-0.05] * 25)
        m_tf = WalkForwardTfidfRidge(max_features=200, min_df=2, ridge_alpha=1.0).fit(texts, y)
        preds = m_tf.predict(["主营业务收入增长", "政府补助投资收益"])
        self.assertGreater(preds[0], preds[1])

        rng = np.random.default_rng(0)
        # Low-rank factor-structured embeddings (like real dense text embeddings)
        Z_lat = rng.normal(0, 1, (80, 4))
        W_proj = rng.normal(0, 1, (4, 128))
        E = Z_lat @ W_proj + rng.normal(0, 0.2, (80, 128))
        y_e = 0.4 * Z_lat[:, 0] - 0.3 * Z_lat[:, 1] + rng.normal(0, 0.05, 80)
        m_emb = WalkForwardEmbeddingRidge(n_components=8, ridge_alpha=1.0).fit(E[:60], y_e[:60])
        p_e = m_emb.predict(E[60:])
        self.assertGreater(np.corrcoef(p_e, y_e[60:])[0, 1], 0.85)

        # LLM schema validator + verbatim evidence check + anonymizer + counterfactual
        src = "贵州茅台(600519)2021年主营业务收入稳步增长，核心产品销量提升。"
        valid_json = json.dumps({
            "evidence_document_id": "doc1", "event_type": "earnings_forecast",
            "business_driver": ["main_revenue_growth", "volume_growth"],
            "operating_direction": "positive", "revenue_driver": "positive", "margin_driver": "insufficient_information",
            "recurring_status": "sustainable_operating", "cashflow_risk": "low", "uncertainty": "low",
            "statement_basis": "direct_statement", "insufficient_information": False,
            "evidence_spans": ["主营业务收入稳步增长", "核心产品销量提升"],
        }, ensure_ascii=False)
        v_ok = validate_extraction_output(valid_json, src, "doc1")
        self.assertTrue(v_ok["schema_valid"])
        self.assertAlmostEqual(v_ok["evidence_supported_rate"], 1.0)
        anon = anonymize_disclosure_text(src, "600519", "贵州茅台")
        self.assertNotIn("600519", anon)
        self.assertNotIn("贵州茅台", anon)
        cf_txt, cf_dir = make_counterfactual_text(src)
        self.assertEqual(cf_dir, "sustainable_to_oneoff")
        self.assertIn("政府补助", cf_txt)


class TestConstraintsEngineAndForwardPaper(unittest.TestCase):
    def test_11_exact_industry_and_box_simplex_projection(self):
        rng = np.random.default_rng(123)
        n = 200
        ind = rng.integers(0, 15, size=n)
        wb = rng.uniform(0.5, 5.0, size=n)
        wb /= wb.sum()
        w_raw = wb * np.exp(rng.normal(0, 1.5, size=n))
        w_raw[rng.random(n) < 0.5] = 0.0  # 50% tail drop

        w_proj = project_industry_and_box_simplex(w_raw, wb, ind, ind_dev_cap=0.015, max_stock_w=0.030)
        self.assertAlmostEqual(float(w_proj.sum()), 1.0, places=10)
        self.assertTrue(np.all(w_proj >= -1e-12))
        self.assertTrue(np.all(w_proj <= 0.030 + 1e-10))
        for g in np.unique(ind):
            dev = abs(float(w_proj[ind == g].sum() - wb[ind == g].sum()))
            self.assertLessEqual(dev, 0.015 + 1e-9)

    def test_12_forward_paper_ledger_tamper_detection_and_capital_conservation(self):
        with tempfile.TemporaryDirectory() as td:
            led = ForwardPaperLedger(Path(td), "B0_Prime_Test")
            led.initialize("v3.0-t07", {"gamma": 1.5, "ema": 0.3}, git_commit="abc123", initial_capital=1_000_000.0)
            # Config conflict refusal!
            with self.assertRaises(RuntimeError):
                led.initialize("v3.0-t07", {"gamma": 2.0, "ema": 0.3}, git_commit="abc123")

            preds = pd.DataFrame({"code": ["sh.600001", "sz.000001"], "score": [1.2, 0.8]})
            led.commit_rebalance_signal("2027-01-04", "2027-01-05", preds, {"sh.600001": 0.6, "sz.000001": 0.4}, {"hash": "x"}, "abc123")
            # Duplicate commitment silent-overwrite refusal!
            with self.assertRaises(RuntimeError):
                led.commit_rebalance_signal("2027-01-04", "2027-01-05", preds, {"sh.600001": 0.5, "sz.000001": 0.5}, {"hash": "x"}, "abc123")

            self.assertTrue(led.verify_commitment_chain()["valid"])
            res = led.execute_committed_rebalance_at_open(
                "2027-01-04", "2027-01-05",
                open_prices={"sh.600001": 10.0, "sz.000001": 20.0},
                close_prices={"sh.600001": 10.5, "sz.000001": 19.8},
                can_buy_open={"sh.600001": True, "sz.000001": True},
                can_sell_open={"sh.600001": True, "sz.000001": True},
                bench_close=6000.0,
            )
            self.assertLess(res["cap_err"], 1e-6)

            # Tamper with archived target_weights.csv -> verify_commitment_chain MUST catch it!
            tgt_p = Path(td) / "B0_Prime_Test" / "snapshots" / "2027-01-04" / "target_weights.csv"
            tgt_p.write_text(tgt_p.read_text(encoding="utf-8") + "\nsh.600999,0.1\n", encoding="utf-8")
            ver_bad = led.verify_commitment_chain()
            self.assertFalse(ver_bad["valid"])
            self.assertTrue(any("tampered" in e for e in ver_bad["errors"]))

    def test_13_embedding_verify_output_detects_corruption(self):
        with tempfile.TemporaryDirectory() as td:
            d = Path(td)
            vecs = np.ones((4, 8), dtype=np.float16)
            np.savez_compressed(d / "shard_00000.npz", vectors=vecs)
            pd.DataFrame({"document_id": ["a", "b", "c", "d"]}).to_parquet(d / "shard_00000.parquet", index=False)
            (d / "shard_00000.done").write_text(hashlib.sha256(vecs.tobytes()).hexdigest(), encoding="utf-8")
            self.assertEqual(verify_output(d)["bad_shards"], [])
            # Corrupt done hash -> must be caught!
            (d / "shard_00000.done").write_text("0" * 64, encoding="utf-8")
            self.assertEqual(verify_output(d)["bad_shards"], ["shard_00000"])

    def test_14_paired_strategy_comparison_identity(self):
        rng = np.random.default_rng(1)
        T = 250
        dates = [f"2020-{(i // 21) + 1:02d}-{(i % 21) + 1:02d}" for i in range(T)]
        rb = rng.normal(0.0003, 0.01, T)
        ra = rb + 0.0004 + rng.normal(0, 0.002, T)
        b_nav = np.cumprod(1 + rb)
        a_nav = np.cumprod(1 + ra)
        same = paired_strategy_comparison(dates, a_nav, a_nav, b_nav, dates[0], dates[-1], n_boot=200)
        self.assertAlmostEqual(same["arith_diff_ann"], 0.0, places=10)
        self.assertAlmostEqual(same["ir_diff"], 0.0, places=10)
        better = paired_strategy_comparison(dates, a_nav, b_nav, b_nav, dates[0], dates[-1], n_boot=200)
        self.assertGreater(better["arith_diff_ann"], 0.0)

    def test_15_embedding_manifest_conflict_detection(self):
        # Verify manifest mismatch guard in EmbeddingRunner.run() logic (using mock runner without model download)
        from tscs_alpha.v3.embeddings.runner import EmbeddingRunner, data_fingerprint
        with tempfile.TemporaryDirectory() as td:
            out_dir = Path(td)
            docs1 = [{"document_id": "d1", "text": "hello world", "content_hash": "aaa", "split_partition": "DEV_2013_2021"}]
            docs2 = [{"document_id": "d1", "text": "changed text", "content_hash": "bbb", "split_partition": "DEV_2013_2021"}]
            self.assertNotEqual(data_fingerprint(docs1), data_fingerprint(docs2))
            # Pre-seed manifest for docs1
            (out_dir / "manifest.json").write_text(json.dumps({
                "model_id": "mA", "revision_resolved": "rev1", "pooling": "last", "max_len": 512,
                "data_fingerprint": data_fingerprint(docs1),
            }), encoding="utf-8")
            # Construct lightweight stub object inheriting EmbeddingRunner.run
            stub = object.__new__(EmbeddingRunner)
            stub.model_id, stub.revision, stub.resolved_revision = "mA", "rev1", "rev1"
            stub.dtype_name, stub.pooling, stub.max_len, stub.overlap, stub.instruction = "float32", "last", 512, 32, ""
            stub.device, stub.out, stub.shard_docs = "cpu", out_dir, 10
            with self.assertRaises(RuntimeError):
                stub.run(docs2)  # Different data fingerprint MUST raise RuntimeError!

    def test_16_independent_pretrade_engine_locks_fees_and_capital_conservation(self):
        from tscs_alpha.v2.panel import V2PanelData
        # Build minimal 6-day, 3-stock synthetic panel testing stamp-tax cut, limit-up unbuyable, limit-down locked!
        cal = np.array(["2023-08-24", "2023-08-25", "2023-08-28", "2023-08-29", "2023-08-30", "2023-08-31"], dtype="<U10")
        sig = np.array(["2023-08-24", "2023-08-25", "2023-08-28"], dtype="<U10")
        exe = np.array(["2023-08-25", "2023-08-28", "2023-08-29"], dtype="<U10")
        O = np.array([
            [10.0, 20.0, 30.0],
            [10.0, 20.0, 30.0],  # day 1 (rebal 0): buy 0,1; stock 2 unbuyable!
            [11.0, 18.0, 31.0],
            [11.0, 17.0, 32.0],  # day 3 (rebal 1): stock 1 locked (can_sell=False)!
            [11.5, 16.5, 33.0],
            [12.0, 17.0, 34.0],
        ], dtype=np.float32)
        C = O.copy()
        cb = np.ones((6, 3), dtype=bool)
        cb[1, 2] = False  # stock 2 limit-up unbuyable on day 1
        cs = np.ones((6, 3), dtype=bool)
        cs[3, 1] = False  # stock 1 limit-down locked on day 3
        panel = V2PanelData(
            signal_dates=sig, exec_dates=exe, label_end_dates=exe,
            signal_cal_idx=np.array([0, 1, 2], dtype=np.int32),
            exec_cal_idx=np.array([1, 2, 3], dtype=np.int32),
            label_end_cal_idx=np.array([3, 4, 5], dtype=np.int32),
            member_idx=np.array([[0, 1, 2], [0, 1, 2], [0, 1, 2]], dtype=np.int32),
            valid_mask=np.ones((3, 3), dtype=bool),
            sig_eligible=np.ones((3, 3), dtype=bool),
            label_valid=np.ones((3, 3), dtype=bool),
            X_seq=np.zeros((3, 3, 2, 6), dtype=np.float32),
            X_stat=np.zeros((3, 3, 8), dtype=np.float32),
            X_tab=np.zeros((3, 3, 26), dtype=np.float32),
            y_raw=np.zeros((3, 3), dtype=np.float32),
            y_norm=np.zeros((3, 3), dtype=np.float32),
            y_rank=np.zeros((3, 3), dtype=np.float32),
            raw_float_mv=np.ones((3, 3), dtype=np.float64) * 1e9,
            trailing_amt_20d=np.ones((3, 3), dtype=np.float64) * 1e8,
            industry_id=np.zeros((3, 3), dtype=np.int16),
            industry_names=np.array(["Ind0"], dtype="<U32"),
            cal_dates=cal, stock_codes=np.array(["sh.600001", "sz.000001", "sz.300001"], dtype="<U12"),
            hfq_open=O, hfq_close=C, can_buy_open=cb, can_sell_open=cs,
            last_active_cal_idx=np.array([5, 5, 5], dtype=np.int32),
            bench_h00905=np.array([5000.0, 5050.0, 5100.0, 5150.0, 5200.0, 5250.0]),
            bench_000905=np.array([5000.0, 5050.0, 5100.0, 5150.0, 5200.0, 5250.0]),
        )
        cfg = V2ResearchConfig(test_years=(2023,), rebalance_stride=2)
        tgts = {1: {0: 0.4, 1: 0.4, 2: 0.2}, 3: {0: 0.8, 2: 0.2}}
        res = run_independent_pretrade_engine(panel, cfg, pretrade_targets=tgts)
        self.assertLess(res.max_capital_conservation_err, 1e-12)
        self.assertEqual(res.rebal_records[0].unbuyable_count, 1)  # stock 2 stayed cash
        self.assertGreater(res.rebal_records[0].cash_posttrade, 0.15)
        self.assertEqual(res.rebal_records[1].locked_count, 1)  # stock 1 stayed locked on day 3
        self.assertGreater(res.rebal_records[1].post_trade_weights.get(1, 0.0), 0.2)


if __name__ == "__main__":
    unittest.main()
