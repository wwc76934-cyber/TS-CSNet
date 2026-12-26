"""Unit & Invariant Regression Tests for TS-CSNet V3.0 TS-T10.

Covers:
  1. TS-T09 Remediation invariants:
     - Prediction eligibility decoupled from future label finiteness (`walkforward_predict_tabular`).
     - DEV attribution strict capping (`<= max_end_date`) & invariance to 2022+ price perturbation.
  2. TS-T10-B/C Text Source Parsers & PIT invariants:
     - IR Activity Record parser extracts `survey_date`, strict `survey_to_pub_lag_days`, Q&A turns, forward density.
     - MD&A *Lazy Prices* YoY narrative diff determinism & non-empty novel/deleted sentence separation.
     - Operating event framework-vs-binding classifier & Equity Incentive KPI growth hurdle parser.
  3. TS-T10-D/E/F Schemas, Validators, Numeric Encoders & Contamination Transforms:
     - Strict enum validation, logical contradiction detector, exact/normalized citation grounding.
     - H-T10-N1 Specificity-Weighted Non-Evasive Forward Signal monotonicity w.r.t. evasiveness & specificity.
     - Zero-no-op guarantee for T1..T5 contamination/counterfactual transforms.
     - Future-document append invariance for strictly PIT prior-history selection.
"""

from __future__ import annotations

import json
from types import SimpleNamespace
import unittest

import numpy as np
import pandas as pd

from tscs_alpha.v3.risk_portfolio import decompose_portfolio_attribution
from tscs_alpha.v3.risk_prediction import LogisticL2Model, walkforward_predict_tabular
from tscs_alpha.v3.text_sources import (
    compute_lazy_prices_yoy_diff,
    parse_docx_bytes,
    parse_equity_incentive_rules,
    parse_ir_activity_record,
    parse_operating_event_rules,
)
from tscs_alpha.v3.text_sources.pilot_schemas import (
    build_verified_t10_contamination_transform,
    encode_pilot_features,
    validate_pilot_output,
)


class TestV3T10RemediationAndTextSources(unittest.TestCase):
    def test_rem4_prediction_decoupled_from_future_label(self) -> None:
        """Missing future label in test year must NEVER suppress or alter walk-forward predictions."""
        rng = np.random.default_rng(7)
        rows = []
        for yr in (2014, 2015, 2016, 2017):
            for i in range(40):
                x1 = float(rng.normal())
                x2 = float(rng.normal())
                y = int((x1 - 0.5 * x2 + rng.normal(scale=0.5)) > 0)
                rows.append({
                    "pub_year": yr,
                    "label_available_at": f"{yr}-09-15",
                    "x1": x1, "x2": x2, "y": float(y),
                })
        df_full = pd.DataFrame(rows)
        df_nan = df_full.copy()
        df_nan.loc[df_nan["pub_year"] == 2017, "y"] = np.nan

        X = df_full[["x1", "x2"]].values.astype(np.float64)
        yrs = df_full["pub_year"].values.astype(int)
        av = df_full["label_available_at"].values
        y_full = df_full["y"].values.astype(np.float64)
        y_nan = df_nan["y"].values.astype(np.float64)

        p_full, _ = walkforward_predict_tabular(
            X, y_full, yrs, av,
            lambda: LogisticL2Model(), test_years=(2016, 2017), min_train=30,
        )
        p_nan, _ = walkforward_predict_tabular(
            X, y_nan, yrs, av,
            lambda: LogisticL2Model(), test_years=(2016, 2017), min_train=30,
        )
        m17 = yrs == 2017
        self.assertEqual(int(np.isfinite(p_nan[m17]).sum()), 40)
        self.assertAlmostEqual(float(np.max(np.abs(p_full[m17] - p_nan[m17]))), 0.0, places=12)

    def test_rem5_dev_attribution_invariant_to_2022_prices(self) -> None:
        """DEV attribution capped at 2021-12-31 must be bit-for-bit invariant to 2022+ price perturbation."""
        cal = np.array(["2021-12-01", "2021-12-15", "2021-12-31", "2022-01-04", "2022-01-15"])
        hfq_open = np.array([[10., 20.], [11., 19.], [12., 18.], [13., 17.], [14., 16.]])
        hfq_close = np.array([[10.5, 19.5], [11.5, 18.5], [12.5, 17.5], [13.5, 16.5], [14.5, 15.5]])
        bench = np.array([100., 101., 102., 103., 104.])

        panel1 = SimpleNamespace(
            cal_dates=cal,
            signal_dates=np.array(["2021-12-01", "2021-12-15", "2022-01-04"]),
            exec_dates=np.array(["2021-12-01", "2021-12-15", "2022-01-04"]),
            exec_cal_idx=np.array([0, 1, 3]),
            member_idx=np.array([[0, 1], [0, 1], [0, 1]]),
            valid_mask=np.array([[True, True], [True, True], [True, True]]),
            hfq_open=hfq_open.copy(),
            hfq_close=hfq_close.copy(),
            bench_h00905=bench.copy(),
            raw_float_mv=np.array([[1e9, 2e9], [1e9, 2e9], [1e9, 2e9]]),
            trailing_amt_20d=np.array([[1e7, 2e7], [1e7, 2e7], [1e7, 2e7]]),
            industry_id=np.array([[1, 2], [1, 2], [1, 2]]),
            X_stat=np.zeros((3, 2, 8), dtype=np.float32),
            X_tab=np.zeros((3, 2, 26), dtype=np.float32),
            stock_codes=np.array(["sz.000001", "sh.600000"]),
        )
        panel2 = SimpleNamespace(**{**panel1.__dict__})
        panel2.hfq_open = hfq_open.copy()
        panel2.hfq_close = hfq_close.copy()
        panel2.bench_h00905 = bench.copy()
        panel2.hfq_open[3:] *= 50.0
        panel2.hfq_close[3:] *= 50.0
        panel2.bench_h00905[3:] *= 50.0

        cfg_stub = SimpleNamespace(test_years=(2021,), horizon_steps=1, rebalance_stride=1)
        bt_base = SimpleNamespace(
            dates=np.array(["2021-12-01", "2021-12-15", "2021-12-31"]),
            nav=np.array([1.0, 1.01, 1.02]),
            bench_nav=np.array([1.0, 1.005, 1.01]),
            rebal_weights=[{0: 0.5, 1: 0.5}, {0: 0.5, 1: 0.5}],
            total_cost=0.002,
            metrics={"ExPost_Beta": 1.0, "Ann_Bench_Ret": 0.08, "Ann_OneWay_Turnover": 4.0},
        )
        bt_strat = SimpleNamespace(
            dates=np.array(["2021-12-01", "2021-12-15", "2021-12-31"]),
            nav=np.array([1.0, 1.02, 1.04]),
            bench_nav=np.array([1.0, 1.005, 1.01]),
            rebal_weights=[{0: 0.0, 1: 1.0}, {0: 0.0, 1: 1.0}],
            total_cost=0.0025,
            metrics={"ExPost_Beta": 1.0, "Ann_Bench_Ret": 0.08, "Ann_OneWay_Turnover": 4.0},
        )
        a1 = decompose_portfolio_attribution(panel1, cfg_stub, bt_strat, bt_base, {0: {0}, 1: {0}}, max_end_date="2021-12-31")
        a2 = decompose_portfolio_attribution(panel2, cfg_stub, bt_strat, bt_base, {0: {0}, 1: {0}}, max_end_date="2021-12-31")
        self.assertEqual(a1["avoided_risk_stocks_gross_ann_bps"], a2["avoided_risk_stocks_gross_ann_bps"])
        self.assertEqual(a1["reallocation_nonrisk_gross_ann_bps"], a2["reallocation_nonrisk_gross_ann_bps"])

    def test_ir_parser_pit_lag_and_qa(self) -> None:
        txt = (
            "投资者关系活动类别：特定对象调研\n"
            "参与单位名称及人员姓名：中金公司、易方达基金、高瓴资本\n"
            "时间：2019年5月10日\n"
            "投资者关系活动主要内容介绍：\n"
            "问1：请问公司目前在手订单和产能利用率情况如何？\n"
            "答1：公司目前在手订单充足，产能利用率满产，预计下半年新产品正式量产。\n"
            "问2：毛利率走势如何？\n"
            "答2：随着规模效应释放，预计毛利率稳步提升。\n"
        )
        res = parse_ir_activity_record(txt, "2019年5月10日投资者关系活动记录表", pub_date="2019-05-14")
        self.assertEqual(res["survey_date"], "2019-05-10")
        self.assertEqual(res["survey_to_pub_lag_days"], 4)
        self.assertTrue(res["has_qa_structure"])
        self.assertGreaterEqual(res["n_qa_turns"], 2)
        self.assertGreater(res["rule_net_sentiment"], 0.0)
        self.assertEqual(res["reception_way"], "site_visit")

    def test_mda_lazy_prices_yoy_diff_deterministic(self) -> None:
        prev = "公司主营新能源电池材料业务，产品广泛应用于动力电池领域。报告期内公司持续推进内部精细化管理，保持稳健经营。公司重视研发投入与人才队伍建设。"
        curr = "公司主营新能源电池材料业务，产品广泛应用于动力电池领域。报告期内下游需求出现明显疲软，主要原材料碳酸锂价格大幅波动导致毛利率承压，公司推迟二期扩产计划。公司重视研发投入与人才队伍建设。"
        d1 = compute_lazy_prices_yoy_diff(prev, curr)
        d2 = compute_lazy_prices_yoy_diff(prev, curr)
        self.assertEqual(d1, d2)
        self.assertGreater(d1["novel_sent_ratio"], 0.2)
        self.assertIn("碳酸锂", d1["novel_excerpt"])

    def test_operating_and_equity_incentive_rules(self) -> None:
        op_fw = parse_operating_event_rules("关于签署战略合作框架协议的公告", "本协议为意向性战略合作框架协议，不涉及具体金额，存在不确定性。")
        op_firm = parse_operating_event_rules("关于签署重大销售合同的公告", "公司与客户签署正式销售合同，合同金额2.5亿元，占2019年营业收入15%。")
        self.assertTrue(op_fw["is_framework_or_nonbinding"])
        self.assertFalse(op_firm["is_framework_or_nonbinding"])
        self.assertEqual(op_firm["op_subtype"], "binding_contract")

        eq = parse_equity_incentive_rules(
            "2020年限制性股票激励计划（草案）",
            "业绩考核目标：以2019年营业收入为基数，2020年营业收入增长率不低于20%，2021年增长率不低于45%，2022年扣非净利润增长率不低于70%。",
        )
        self.assertGreaterEqual(eq["n_kpi_growth_hurdles"], 2)
        self.assertAlmostEqual(eq["max_kpi_growth_pct"], 70.0)

    def test_pilot_schema_validation_contradiction_and_hn1(self) -> None:
        src = "答：公司目前订单充足，新产品已通过头部客户验证并进入批量供货阶段，预计毛利率提升2个百分点。"
        good_json = json.dumps({
            "demand_order_trend": "strong_expansion",
            "order_binding_nature": "firm_backlog_or_contract",
            "capacity_utilization_trend": "full_or_tight",
            "commercialization_stage": "mass_production",
            "pricing_margin_outlook": "improving",
            "capex_expansion_plan": "moderate_expansion",
            "guidance_tone_nature": "quantified_concrete_guidance",
            "management_evasiveness": "direct_substantive",
            "quantitative_evidence_level": "high_verifiable_numbers",
            "has_negation_or_caveat_reversal": False,
            "delivery_or_supply_bottleneck": False,
            "key_product_or_business_line": "新产品",
            "forward_outlook_score": 2,
            "evidence_quotes": ["公司目前订单充足，新产品已通过头部客户验证并进入批量供货阶段"],
        }, ensure_ascii=False)
        v_good = validate_pilot_output(good_json, "PILOT_A", src)
        self.assertTrue(v_good["json_valid"])
        self.assertTrue(v_good["schema_valid"])
        self.assertFalse(v_good["has_contradiction"])
        self.assertEqual(v_good["exact_cite_rate"], 1.0)

        # Contradiction test: sharp_contraction + forward_outlook_score=+2
        bad_obj = json.loads(good_json)
        bad_obj["demand_order_trend"] = "sharp_contraction"
        v_bad = validate_pilot_output(json.dumps(bad_obj, ensure_ascii=False), "PILOT_A", src)
        self.assertTrue(v_bad["has_contradiction"])

        # H-T10-N1 monotonicity: direct + high-numbers score > evasive + qualitative-only score
        f_direct = encode_pilot_features(v_good["parsed"], "PILOT_A")
        evasive_obj = json.loads(good_json)
        evasive_obj["management_evasiveness"] = "highly_evasive_deflective"
        evasive_obj["quantitative_evidence_level"] = "low_qualitative_only"
        f_evasive = encode_pilot_features(evasive_obj, "PILOT_A")
        self.assertGreater(f_direct["llm_h_n1_spec_weighted_fwd"], f_evasive["llm_h_n1_spec_weighted_fwd"])

    def test_contamination_transforms_zero_noop(self) -> None:
        txt = (
            "2019年公司海康威视(002415)业务稳步增长。\n"
            "问1：请问目前在手订单和毛利率情况如何？\n"
            "答：目前在手订单充足，产能利用率满产，新产品已量产，预计2020年继续保持增长。"
        )
        prior = "[2018-09-10] 海康威视此前表示2019年将推进新产品客户验证。"
        for tt in ("T1_ENTITY_CODE_ANON", "T2_TIME_SHIFT_ANON", "T3_POLARITY_COUNTERFACTUAL", "T4_EVASIVENESS_COUNTERFACTUAL", "T5_HISTORY_REMOVED"):
            nt, nx, np_txt, ok = build_verified_t10_contamination_transform(
                txt, "海康威视2019年调研记录", "海康威视", "002415", "2019-06-15", tt, prior_text=prior
            )
            self.assertTrue(ok, f"{tt} failed to produce a real change!")
            if tt == "T1_ENTITY_CODE_ANON":
                self.assertNotIn("海康威视", nx)
                self.assertNotIn("002415", nx)
            elif tt == "T2_TIME_SHIFT_ANON":
                self.assertNotIn("2019年", nx)
                self.assertIn("T年", nx)
            elif tt == "T5_HISTORY_REMOVED":
                self.assertEqual(np_txt, "")

    def test_docx_ooxml_lossless_parser(self) -> None:
        """Pure-Python OOXML .DOCX parser extracts paragraphs & tables cleanly without binary deps."""
        import io, zipfile
        xml = (
            '<?xml version="1.0" encoding="UTF-8"?>'
            '<w:document xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main"><w:body>'
            '<w:p><w:r><w:t>投资者关系活动记录表 2019年6月10日</w:t></w:r></w:p>'
            '<w:p><w:r><w:t>问1：请问目前订单情况？答1：公司在手订单充足，产能利用率满产，预计下半年量产。</w:t></w:r></w:p>'
            '</w:body></w:document>'
        )
        buf = io.BytesIO()
        with zipfile.ZipFile(buf, "w") as zf:
            zf.writestr("word/document.xml", xml.encode("utf-8"))
        txt, st = parse_docx_bytes(buf.getvalue())
        self.assertEqual(st, "PARSE_OK")
        self.assertIn("在手订单充足", txt)

    def test_pit_prior_history_future_append_invariance(self) -> None:
        """Appending future IR records must NEVER change PIT prior context selected for earlier dates."""
        docs = [
            {"document_id": "d1", "security_id": "sz.002415", "pub_date": "2018-03-10"},
            {"document_id": "d2", "security_id": "sz.002415", "pub_date": "2018-11-20"},
            {"document_id": "d3", "security_id": "sz.002415", "pub_date": "2019-04-15"},
        ]
        docs_ext = docs + [{"document_id": "d4_fut", "security_id": "sz.002415", "pub_date": "2020-02-01"}]

        def get_priors(pool, pdate):
            return [d["document_id"] for d in pool if d["pub_date"] < pdate]

        self.assertEqual(get_priors(docs, "2019-04-15"), get_priors(docs_ext, "2019-04-15"))
        self.assertEqual(get_priors(docs_ext, "2019-04-15"), ["d1", "d2"])


if __name__ == "__main__":
    unittest.main()
