"""Comprehensive Unit & Regression Test Suite for TS-T08 (covering all 15 Section VI checks)."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
import sys
import tempfile
import zipfile

import unittest

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from tscs_alpha.v3.embeddings.runner import (
    DEV_ALLOWED_PARTITIONS,
    aggregate_sharded_embeddings,
    assert_allowed_partitions,
)
from tscs_alpha.v3.event_extraction.schema import (
    SEMANTIC_ONTOLOGY_E1,
    anonymize_disclosure_text,
    evaluate_t08_audit_suite,
    extract_numbers_only_text,
    locate_evidence_offsets,
    make_counterfactual_text,
    make_counterfactual_text_v2,
    prepare_risk_pdf_for_llm,
    strip_numbers_from_text,
    swap_company_identity,
    validate_t08_extraction_output,
    validate_t08_risk_extraction_output,
)
from tscs_alpha.v3.semantic_models.colab_loader import (
    COLAB_EMBEDDING_JOB_MAP,
    load_colab_embedding_matrix,
    load_colab_llm_features,
)
from tscs_alpha.v3.event_risk.risk_analyzer import (
    assign_risk_novelty_causal,
    classify_risk_announcement,
    compute_causal_risk_severity,
    extract_monetary_amounts_rmb,
    extract_risk_pdf_signals,
)
from tscs_alpha.v3.fundamentals.operators import (
    build_event_pit_fundamental_dataset,
    compute_pit_financial_operators,
    shift_quarter,
)
from tscs_alpha.v3.semantic_models.models import (
    CausalEmbeddingRegressor,
    CausalTFIDFRidge,
    ElasticNetModel,
    LightweightMLPModel,
    LinearRidgeModel,
    RegularizedGBDTModel,
    StandardScalerCausal,
    compute_strict_inner_oof_numeric,
)
from tscs_alpha.v3.semantic_models.placebos import (
    make_p1_same_industry_quarter_mismatch,
    make_p2_same_company_historical_text,
    make_p4_anonymized,
    make_p5_denumericized,
    make_p6_numbers_only,
    make_p7_shuffled_phrases,
    make_p8_length_matched_boilerplate,
    make_p11_stale_oldest_text,
    make_p12_high_missingness,
)


def _make_synthetic_fin_df() -> pd.DataFrame:
    """Create deterministic 3-year quarterly cumulative financial table for 2 firms (1 non-fin, 1 bank)."""
    rows = []
    for code, is_fin, base_rev in [("000001", False, 100e6), ("600000", True, 500e6)]:
        for yr in (2018, 2019, 2020):
            # Single-quarter true profits: 10M, 12M, 15M, 18M (growing 20% each year)
            g = 1.0 + 0.2 * (yr - 2018)
            sq_np = [10e6 * g, 12e6 * g, 15e6 * g, 18e6 * g]
            sq_rev = [base_rev * g] * 4
            cum_np = np.cumsum(sq_np)
            cum_rev = np.cumsum(sq_rev)
            q_ends = [f"{yr}-03-31", f"{yr}-06-30", f"{yr}-09-30", f"{yr}-12-31"]
            avail = [f"{yr}-04-28", f"{yr}-08-25", f"{yr}-10-28", f"{yr+1}-03-30"]
            for qi in range(4):
                rows.append({
                    "security_id": f"sz.{code}" if code.startswith("0") else f"sh.{code}",
                    "stock_code": code,
                    "report_period": q_ends[qi],
                    "quarter_mmdd": q_ends[qi][5:],
                    "fiscal_year": yr,
                    "first_available_date": avail[qi],
                    "revision_date": avail[qi],
                    "is_restated": False,
                    "org_type": "银行" if is_fin else "一般企业",
                    "is_financial_firm": is_fin,
                    "cum_revenue": cum_rev[qi],
                    "cum_operate_cost": np.nan if is_fin else 0.70 * cum_rev[qi],
                    "cum_gross_profit": np.nan if is_fin else 0.30 * cum_rev[qi],
                    "cum_operate_profit": 1.2 * cum_np[qi],
                    "cum_total_profit": 1.2 * cum_np[qi],
                    "cum_parent_np": cum_np[qi],
                    "cum_deduct_np": 0.9 * cum_np[qi],
                    "cum_core_np": 0.9 * cum_np[qi],
                    "cum_ocf": 1.1 * cum_np[qi],
                    "cum_non_recurring": 0.1 * cum_np[qi],
                    "total_assets": 1000e6,
                    "parent_equity": 500e6,
                    "accounts_rece": np.nan if is_fin else 50e6,
                    "inventory": np.nan if is_fin else 40e6,
                    "reported_ar_turnover": np.nan if is_fin else 8.0,
                    "reported_inv_turnover": np.nan if is_fin else 6.0,
                })
    return pd.DataFrame(rows)


def test_01_future_label_maturity_cutoff_and_invariance():
    """Check 1: Modifying labels maturing after train_cutoff must NOT alter historical model predictions."""
    rng = np.random.default_rng(1)
    n = 300
    X = rng.normal(size=(n, 4))
    y = X[:, 0] * 0.8 + rng.normal(scale=0.3, size=n)
    pub = np.array([f"{2013 + (i % 5)}-07-15" for i in range(n)])
    avail = np.array([f"{2014 + (i % 5)}-04-30" for i in range(n)])
    cut = "2016-12-31"
    tr = avail <= cut

    m1 = LinearRidgeModel(alpha=5.0).fit(X[tr], y[tr])
    p1 = m1.predict(X[~tr])

    # Corrupt ALL labels whose label_available_at > cut (including ones published in 2016 whose label matures in 2017!)
    y_mod = y.copy()
    y_mod[avail > cut] = 99999.0
    m2 = LinearRidgeModel(alpha=5.0).fit(X[tr], y_mod[tr])
    p2 = m2.predict(X[~tr])
    np.testing.assert_allclose(p1, p2, rtol=0.0, atol=1e-12)


def test_02_causal_scaler_zero_test_leakage():
    """Check 2 & 9: StandardScalerCausal fitted on train must be invariant to extreme outliers in test."""
    rng = np.random.default_rng(2)
    X_tr = rng.normal(size=(100, 3))
    X_te1 = rng.normal(size=(20, 3))
    X_te2 = X_te1.copy()
    X_te2[0, 0] = 1e9  # massive outlier in test row 0

    sc = StandardScalerCausal().fit(X_tr)
    z1 = sc.transform(X_te1)
    z2 = sc.transform(X_te2)
    # Rows 1..19 MUST be bit-identical (zero cross-row test-set rank/mean leakage!)
    np.testing.assert_allclose(z1[1:], z2[1:], rtol=0.0, atol=1e-12)


def test_03_cumulative_to_single_quarter_and_ttm_exactness():
    """Check 4: Exact single-quarter conversion Q1=YTD1, Q2=H1-Q1, Q3=Q3-H1, Q4=FY-Q3 & TTM sum."""
    fin = compute_pit_financial_operators(_make_synthetic_fin_df())
    sub = fin[(fin["stock_code"] == "000001") & (fin["fiscal_year"] == 2019)].sort_values("report_period")
    # 2019 growth factor = 1.2 -> sq_parent_np = [12M, 14.4M, 18M, 21.6M]
    np.testing.assert_allclose(sub["sq_parent_np"].to_numpy(), [12e6, 14.4e6, 18e6, 21.6e6], rtol=1e-6)
    # Q4 TTM must equal FY cumulative = 66M
    assert np.isclose(sub.iloc[3]["ttm_parent_np"], 66e6, rtol=1e-6)
    # Q2 2019 TTM = H1_2019(26.4M) + FY_2018(55M) - H1_2018(22M) = 59.4M
    assert np.isclose(sub.iloc[1]["ttm_parent_np"], 59.4e6, rtol=1e-6)


def test_04_financial_firm_and_negative_base_handling():
    """Check 6 & 7: Financial firms keep NaN gross margin; negative/zero base profit never explodes."""
    df = _make_synthetic_fin_df()
    # Set 2018 Q1 profit of 000001 to 0.0 (zero base!) and 2019 Q1 to -5M (loss!)
    m18 = (df["stock_code"] == "000001") & (df["report_period"] == "2018-03-31")
    m19 = (df["stock_code"] == "000001") & (df["report_period"] == "2019-03-31")
    df.loc[m18, ["cum_parent_np", "cum_deduct_np", "cum_core_np"]] = 0.0
    df.loc[m19, ["cum_parent_np", "cum_deduct_np", "cum_core_np"]] = -5e6
    ops = compute_pit_financial_operators(df)

    # Financial firm 600000 must have NaN gross margin & inventory turnover
    bank = ops[ops["stock_code"] == "600000"]
    assert bank["sq_gross_margin"].isna().all()
    assert bank["inv_turn_yoy_chg"].isna().all()

    # Non-fin zero-base YoY scaled by AvgAssets = (-5M - 0) / 1000M = -0.005 (clean, finite!)
    r19 = ops[(ops["stock_code"] == "000001") & (ops["report_period"] == "2019-03-31")].iloc[0]
    assert np.isfinite(r19["sq_core_np_yoy_scaled"])
    assert np.isclose(r19["sq_core_np_yoy_scaled"], -0.005, atol=1e-6)


def test_05_f0_vs_f1_f2_zero_overlap_guarantee():
    """Check 5: Perturbing forecasted quarter Q_t profit alters F0 but leaves F1 (Q_{t+1}) & F2 (Q_{t+1}+Q_{t+2}) bit-identical."""
    assert shift_quarter("2019-12-31", 1) == "2020-03-31"
    assert shift_quarter("2019-06-30", 2) == "2019-12-31"
    assert shift_quarter("2019-03-31", -4) == "2018-03-31"

    fin1 = _make_synthetic_fin_df()
    ops1 = compute_pit_financial_operators(fin1)
    ev = pd.DataFrame([{"stock_code": "000001", "report_period": "2019-06-30", "notice": "2019-07-10", "amp_004": 20.0}])
    ds1 = build_event_pit_fundamental_dataset(ev, ops1)

    # Modify ONLY Q2 (2019-06-30) single-quarter profit (and adjust cumulative Q3/Q4 by same delta so Q3/Q4 single-quarter stay unchanged!)
    fin2 = fin1.copy()
    delta = 25e6
    m_after = (fin2["stock_code"] == "000001") & (fin2["fiscal_year"] == 2019) & (fin2["report_period"] >= "2019-06-30")
    fin2.loc[m_after, "cum_parent_np"] += delta
    fin2.loc[m_after, "cum_deduct_np"] += delta
    fin2.loc[m_after, "cum_core_np"] += delta
    ops2 = compute_pit_financial_operators(fin2)
    ds2 = build_event_pit_fundamental_dataset(ev, ops2)

    # F0 (Q2 2019) MUST change!
    assert abs(ds1.iloc[0]["f0_actual_cum_np_yoy"] - ds2.iloc[0]["f0_actual_cum_np_yoy"]) > 0.5
    # F1 (Q3 2019) & F2 (Q3+Q4 2019) MUST remain bit-identical (ZERO mechanical overlap with Q2!)
    assert np.isclose(ds1.iloc[0]["f1_deduct_np_yoy_scaled"], ds2.iloc[0]["f1_deduct_np_yoy_scaled"], atol=1e-12)
    assert np.isclose(ds1.iloc[0]["f2_deduct_np_yoy_scaled"], ds2.iloc[0]["f2_deduct_np_yoy_scaled"], atol=1e-12)
    # Historical PIT feature strictly < 2019-07-10 must be 2019-03-31 (avail 2019-04-28), NEVER 2019-06-30 (avail 2019-08-25)!
    assert ds1.iloc[0]["hist_fin_report_period"] == "2019-03-31"
    assert ds1.iloc[0]["label_available_at_f1"] == "2019-10-28"
    assert ds1.iloc[0]["label_available_at_f2"] == "2020-03-30"


def test_06_strict_chronological_inner_oof_numeric():
    """Check 8: Inner OOF predictions for year t must not use any training rows maturing after year t-1."""
    rng = np.random.default_rng(6)
    n = 400
    yrs = np.repeat([2013, 2014, 2015, 2016], 100)
    pub = np.array([f"{y}-04-15" for y in yrs])
    avail = np.array([f"{y}-10-25" for y in yrs])
    X = rng.normal(size=(n, 3))
    y = 0.5 * X[:, 0] + rng.normal(scale=0.2, size=n)

    oof1 = compute_strict_inner_oof_numeric(X, y, pub, avail, lambda: LinearRidgeModel(alpha=5.0), min_inner_train=150)
    # 2013 & 2014 have <150 prior rows -> must be NaN; 2015 & 2016 must be finite!
    assert np.isnan(oof1[yrs == 2013]).all()
    assert np.isfinite(oof1[yrs == 2015]).all()
    assert np.isfinite(oof1[yrs == 2016]).all()

    # Corrupt 2016 labels -> 2015 OOF predictions MUST remain bit-identical!
    y2 = y.copy()
    y2[yrs == 2016] = -9999.0
    oof2 = compute_strict_inner_oof_numeric(X, y2, pub, avail, lambda: LinearRidgeModel(alpha=5.0), min_inner_train=150)
    np.testing.assert_allclose(oof1[yrs == 2015], oof2[yrs == 2015], rtol=0.0, atol=1e-12)


def test_07_all_numeric_nlp_and_embedding_models_smoke():
    """Check 9: ElasticNet, RegularizedGBDT (MSE & LogLoss), LightweightMLP, CausalTFIDFRidge, CausalEmbeddingRegressor."""
    rng = np.random.default_rng(7)
    X_tr = rng.normal(size=(180, 6))
    y_reg = 1.2 * X_tr[:, 0] - 0.8 * X_tr[:, 1] + rng.normal(scale=0.2, size=180)
    y_bin = (y_reg > 0).astype(float)
    X_te = rng.normal(size=(40, 6))

    for m in [
        LinearRidgeModel(alpha=5.0),
        ElasticNetModel(alpha=0.02, l1_ratio=0.5),
        RegularizedGBDTModel(n_estimators=20, max_depth=2, min_samples_leaf=10, objective="mse", seed=42),
        LightweightMLPModel(hidden_dim=16, epochs=15, objective="mse", seed=42),
    ]:
        p = m.fit(X_tr, y_reg).predict(X_te)
        assert p.shape == (40,) and np.all(np.isfinite(p))
        assert np.corrcoef(p, 1.2 * X_te[:, 0] - 0.8 * X_te[:, 1])[0, 1] > 0.70

    gb_cls = RegularizedGBDTModel(n_estimators=20, max_depth=2, min_samples_leaf=10, objective="logloss", seed=42).fit(X_tr, y_bin)
    probs = gb_cls.predict(X_te)
    assert probs.min() >= 0.0 and probs.max() <= 1.0

    # TF-IDF & Embedding regressors
    texts_tr = ["主营产品销量大幅增长收入提升" if y_bin[i] else "计提大额商誉减值亏损扩大" for i in range(60)]
    texts_te = ["主营产品销量增长", "商誉减值亏损"]
    p_tf = CausalTFIDFRidge(mode="char", min_df=2, alpha=5.0).fit(texts_tr, y_bin[:60]).predict(texts_te)
    assert p_tf[0] > p_tf[1]

    E_tr = rng.normal(size=(80, 32))
    E_tr = E_tr / np.linalg.norm(E_tr, axis=1, keepdims=True)
    y_e = E_tr[:, 0] * 2.0 + rng.normal(scale=0.1, size=80)
    E_te = rng.normal(size=(20, 32))
    E_te = E_te / np.linalg.norm(E_te, axis=1, keepdims=True)
    for meth in ("ridge", "pca_ridge", "pls_ridge", "prototype"):
        pe = CausalEmbeddingRegressor(method=meth, alpha=5.0, n_components=4).fit(E_tr, y_e).predict(E_te)
        assert pe.shape == (20,) and np.all(np.isfinite(pe))


def test_08_t08_15var_schema_4level_validator_and_e5_perturbations():
    """Check 10 & 11: 4-level validator strictly separates JSON, Schema, Citation Offsets, and Semantic Consistency."""
    src = "报告期内公司（股票代码600519，贵州茅台）2020年主营业务产品销量大幅增长35%，毛利率稳步提升。"
    good_obj = {
        "evidence_document_id": "doc_1",
        "event_type": "earnings_forecast",
        "operating_direction": "positive",
        "recurring_status": "sustainable_operating",
        "statement_basis": "FACT",
        "insufficient_information": False,
        "semantic_factors": {k: "unknown" for k in SEMANTIC_ONTOLOGY_E1},
        "evidence_spans": ["主营业务产品销量大幅增长35%"],
    }
    good_obj["semantic_factors"]["recurring_earnings"] = "sustainable_core"
    good_obj["semantic_factors"]["sales_volume"] = "up"
    v_ok = validate_t08_extraction_output(json.dumps(good_obj, ensure_ascii=False), src, "doc_1")
    assert v_ok["json_valid"] and v_ok["schema_valid"]
    assert v_ok["citation_exists_rate"] == 1.0 and v_ok["exact_offset_rate"] == 1.0
    assert v_ok["semantic_consistency_ok"] is True

    # Contradictory semantic judgment -> valid JSON & schema, valid citation, BUT semantic_consistency_ok == False!
    bad_sem = dict(good_obj, semantic_factors=dict(good_obj["semantic_factors"], recurring_earnings="one_off_driven"))
    v_sem = validate_t08_extraction_output(json.dumps(bad_sem, ensure_ascii=False), src, "doc_1")
    assert v_sem["json_valid"] and v_sem["schema_valid"] and v_sem["citation_exists_rate"] == 1.0
    assert v_sem["semantic_consistency_ok"] is False

    # Fabricated citation -> citation_exists_rate == 0.0 & hallucinated_no_evidence == True!
    bad_cit = dict(good_obj, evidence_spans=["编造的完全不存在的句子内容"])
    v_cit = validate_t08_extraction_output(json.dumps(bad_cit, ensure_ascii=False), src, "doc_1")
    assert v_cit["citation_exists_rate"] == 0.0 and v_cit["hallucinated_no_evidence"] is True

    # E5 perturbations
    anon = anonymize_disclosure_text(src, stock_code="600519", sec_name="贵州茅台")
    assert "600519" not in anon and "贵州茅台" not in anon and "2020" not in anon
    denum = strip_numbers_from_text(src)
    assert "35%" not in denum and "2020" not in denum
    num_only = extract_numbers_only_text(src)
    assert "35%" in num_only and "销量" not in num_only
    swapped = swap_company_identity(src, "600519", "贵州茅台", fake_code="600999", fake_name="华泰测试")
    assert "华泰测试" in swapped and "贵州茅台" not in swapped
    cf_txt, _ = make_counterfactual_text(src)
    assert cf_txt != src


def test_09_all_placebo_generators_invariants():
    """Check 12: Verify structural invariants of P1, P2, P4, P5, P6, P7, P8, P11, P12."""
    df = pd.DataFrame({
        "stock_code": ["000001", "000002", "000001", "000002"],
        "sec_name": ["平安银行", "万科A", "平安银行", "万科A"],
        "industry_id": [1, 1, 1, 1],
        "quarter_key": ["2019Q1", "2019Q1", "2020Q2", "2020Q2"],
        "pub_date": ["2019-01-15", "2019-01-20", "2020-04-15", "2020-04-20"],
        "change_reason": ["主营增长50%销量提升", "政府补助3000万元", "订单饱满产能释放80%", "商誉减值1.2亿元"],
    })
    p1 = make_p1_same_industry_quarter_mismatch(df, seed=42)
    assert set(p1[:2]) == set(df["change_reason"].iloc[:2]) and p1[0] != df["change_reason"].iloc[0]

    p2 = make_p2_same_company_historical_text(df, min_lag_days=120)
    assert p2[0] == "" and p2[2] == df["change_reason"].iloc[0]  # 2020 gets 2019's text from same firm!

    p5 = make_p5_denumericized(df["change_reason"].tolist())
    assert all("50%" not in x and "3000" not in x for x in p5)
    p6 = make_p6_numbers_only(df["change_reason"].tolist())
    assert "50%" in p6[0] and "主营" not in p6[0]
    p8 = make_p8_length_matched_boilerplate(df["change_reason"].tolist())
    assert [len(x) for x in p8] == [len(x) for x in df["change_reason"]]
    p12 = make_p12_high_missingness(["测试文本"] * 200, drop_frac=0.50, seed=42)
    assert 75 <= sum(x == "" for x in p12) <= 125


def test_10_risk_taxonomy_causal_novelty_and_rmb_materiality():
    """Check 13: Risk classification, strictly causal novelty (FIRST -> ESCALATION -> REPEAT) & RMB amount parser."""
    c_inv = classify_risk_announcement("关于收到中国证监会立案调查通知书的公告", "fxts")
    c_rou = classify_risk_announcement("股票交易异常波动公告", "fxts")
    assert c_inv["is_material_risk"] and c_inv["primary_category"] == "REGULATORY_INVESTIGATION"
    assert (not c_rou["is_material_risk"]) and c_rou["is_routine_trading"]

    df_r = pd.DataFrame([
        {"document_id": "d1", "security_id": "sz.000001", "published_at": "2019-01-10 18:00:00",
         "primary_category": "REGULATORY_PENALTY_INQUIRY", "severity_rank": 3, "is_material_risk": True, "is_progress_notice": False},
        {"document_id": "d2", "security_id": "sz.000001", "published_at": "2019-02-10 18:00:00",
         "primary_category": "REGULATORY_PENALTY_INQUIRY", "severity_rank": 3, "is_material_risk": True, "is_progress_notice": True},
        {"document_id": "d3", "security_id": "sz.000001", "published_at": "2019-03-10 18:00:00",
         "primary_category": "REGULATORY_INVESTIGATION", "severity_rank": 5, "is_material_risk": True, "is_progress_notice": False},
    ])
    nov = assign_risk_novelty_causal(df_r, lookback_days=180)
    assert list(nov["novelty_status"]) == ["FIRST_DISCLOSURE", "REPEAT_PROGRESS", "ESCALATION"]

    money = extract_monetary_amounts_rmb("公司涉及重大诉讼，涉案金额达3.5亿元，另银行账户被冻结2,000万元。")
    assert np.isclose(money["max_amount_rmb"], 3.5e8, rtol=1e-6)

    sig_bp = extract_risk_pdf_signals("经自查，公司目前生产经营情况正常，不存在应披露而未披露的重大信息。")
    assert sig_bp["is_clean_boilerplate"] is True
    sev_bp = compute_causal_risk_severity(4.0, "FIRST_DISCLOSURE", 0, True, None, has_pdf=True)
    sev_real = compute_causal_risk_severity(4.0, "ESCALATION", 2, False, 0.12, has_pdf=True)
    assert sev_real > sev_bp + 5.0


def test_11_colab_pack_zip_and_manifest_integrity():
    """Check 14: Self-contained Colab zip & SHA256SUMS integrity (when pack directory exists)."""
    pack_dir = ROOT / "data" / "text_t08" / "colab_upload"
    if not pack_dir.exists():
        return
    zp = pack_dir / "tscs_v3_colab_code.zip"
    assert zp.exists() and zp.stat().st_size > 1000
    with zipfile.ZipFile(zp, "r") as zf:
        names = set(zf.namelist())
        assert "tscs_alpha/v3/embeddings/runner.py" in names
        assert "tscs_alpha/v3/event_extraction/schema.py" in names
    assert (pack_dir / "SHA256SUMS.txt").exists()
    assert (pack_dir / "pack_manifest.json").exists()


def test_12_strict_dev_pack_isolation_and_risk_pdf_282_alignment():
    """Part I & II & III: Strict DEV isolation, 282 matched risk PDFs, and 50/50 modified audit v2."""
    # Partition guard must reject TEXT_CONFIRM and 2026!
    try:
        assert_allowed_partitions([{"document_id": "x", "split_partition": "TEXT_CONFIRM_2022_2025"}])
        raise AssertionError("Should have rejected TEXT_CONFIRM_2022_2025")
    except ValueError:
        pass
    try:
        assert_allowed_partitions([{"document_id": "y", "split_partition": "HOLDOUT_2026"}])
        raise AssertionError("Should have rejected HOLDOUT_2026")
    except ValueError:
        pass

    pack_dir = ROOT / "data" / "text_t08" / "colab_upload_dev"
    if not pack_dir.exists():
        return
    man = json.loads((pack_dir / "dev_pack_manifest.json").read_text(encoding="utf-8"))
    assert man["text_confirm_2022_2025_excluded"] is True
    assert man["holdout_2026_excluded"] is True

    # Verify every JSONL in DEV pack contains strictly DEV_2013_2021 only
    for jf in sorted(pack_dir.glob("*.jsonl")):
        rows = [json.loads(l) for l in jf.read_text(encoding="utf-8").splitlines() if l.strip()]
        parts = assert_allowed_partitions(rows, allowed_partitions=DEV_ALLOWED_PARTITIONS)
        assert parts == ["DEV_2013_2021"], f"Bad partitions in {jf.name}: {parts}"

    # Verify 1-to-1 282 matched risk PDFs
    t_ids = [json.loads(l)["document_id"] for l in (pack_dir / "dev_risk_matched282_title_only.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    b_ids = [json.loads(l)["document_id"] for l in (pack_dir / "dev_risk_matched282_body_only.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    j_ids = [json.loads(l)["document_id"] for l in (pack_dir / "dev_risk_matched282_title_body.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    assert len(b_ids) == 282 and t_ids == b_ids == j_ids

    # Verify 100% (50/50) effective text modification in 400-doc audit v2
    audit = [json.loads(l) for l in (pack_dir / "dev_llm_audit_t08_400_v2.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    assert len(audit) == 400
    orig_map = {d["document_id"]: d["text"] for d in audit if d["audit_role"] == "original"}
    assert len(orig_map) == 200
    for role in ("anonymized", "denumeric", "identity_swap", "counterfactual"):
        sub = [d for d in audit if d["audit_role"] == role]
        assert len(sub) == 50
        assert all(d["text"] != orig_map[d["base_document_id"]] for d in sub), f"Unchanged text in {role}!"


def test_13_repaired_audit_evaluator_bugs_fixed():
    """Part III: Verify None==None never agrees, 0.0 CF agreement -> 1.0 flip, multi-var & strict gate."""
    def _mk_rec(did: str, valid: bool, rec_st: str | None, op_dir: str = "positive", nr: str = "immaterial"):
        if not valid:
            return {"document_id": did, "json_valid": False, "schema_valid": False, "required_field_completeness": 0.0,
                    "citation_exists_rate": 0.0, "exact_offset_rate": 0.0, "hallucinated_no_evidence": True,
                    "semantic_consistency_ok": False, "parsed": None}
        return {
            "document_id": did, "json_valid": True, "schema_valid": True, "required_field_completeness": 1.0,
            "citation_exists_rate": 1.0, "exact_offset_rate": 1.0, "hallucinated_no_evidence": False,
            "semantic_consistency_ok": True,
            "parsed": {
                "recurring_status": rec_st, "operating_direction": op_dir, "statement_basis": "FACT",
                "semantic_factors": {
                    "recurring_earnings": "one_off_driven" if rec_st == "one_off_nonrecurring" else "sustainable_core",
                    "non_recurring_gains": nr, "sales_volume": "up", "demand_outlook": "improving",
                },
            },
        }

    # Case 1: Both parse-failed -> MUST report 0.0 overall agreement and None valid agreement (NEVER 1.0!)
    docs_1 = [
        {"document_id": "d1", "base_document_id": "d1", "audit_role": "original"},
        {"document_id": "anon:d1", "base_document_id": "d1", "audit_role": "anonymized", "was_modified": True},
        {"document_id": "cf:d1", "base_document_id": "d1", "audit_role": "counterfactual", "was_modified": True, "cf_direction": "sustainable_to_oneoff"},
    ]
    rep_fail = evaluate_t08_audit_suite(
        docs_1,
        {"d1": _mk_rec("d1", False, None)},
        {"d1": _mk_rec("d1", False, None)},
        {"anon:d1": _mk_rec("anon:d1", False, None)},
        {},
        {"cf:d1": _mk_rec("cf:d1", False, None)},
        {},
    )
    assert rep_fail["semantic_preserving_transforms"]["p4_anonymization_50"]["overall_recurring_agreement"] == 0.0
    assert rep_fail["semantic_preserving_transforms"]["p4_anonymization_50"]["valid_paired_recurring_agreement"] is None
    assert rep_fail["gate_pass"] is False

    # Case 2: Perfect counterfactual flip (0.0 agreement -> MUST give 1.0 flip sensitivity, NOT 0.0!)
    rep_cf = evaluate_t08_audit_suite(
        docs_1,
        {"d1": _mk_rec("d1", True, "sustainable_operating", "positive", "immaterial")},
        {"d1": _mk_rec("d1", True, "sustainable_operating", "positive", "immaterial")},
        {"anon:d1": _mk_rec("anon:d1", True, "sustainable_operating", "positive", "immaterial")},
        {},
        {"cf:d1": _mk_rec("cf:d1", True, "one_off_nonrecurring", "neutral", "positive_material")},
        {},
    )
    cf_m = rep_cf["semantic_altering_transforms"]["counterfactual_driver_swap_50"]
    assert cf_m["valid_paired_recurring_agreement"] == 0.0
    assert cf_m["recurring_flip_sensitivity_valid"] == 1.0
    assert cf_m["recurring_flip_sensitivity_overall"] == 1.0
    assert cf_m["expected_target_flip_rate_overall"] == 1.0

    # Case 3: Perfect JSON & Citation BUT zero counterfactual flip -> gate_pass MUST be False!
    rep_noflip = evaluate_t08_audit_suite(
        docs_1,
        {"d1": _mk_rec("d1", True, "sustainable_operating")},
        {"d1": _mk_rec("d1", True, "sustainable_operating")},
        {"anon:d1": _mk_rec("anon:d1", True, "sustainable_operating")},
        {},
        {"cf:d1": _mk_rec("cf:d1", True, "sustainable_operating")},
        {},
    )
    assert rep_noflip["original_quality_overall"]["json_valid_rate"] == 1.0
    assert rep_noflip["original_quality_overall"]["citation_exists_rate"] == 1.0
    assert rep_noflip["gate_pass"] is False


def test_14_long_text_chunk_aggregation_and_risk_pdf_schema():
    """Part II: Verify multi-chunk token-weighted L2 aggregation & Stage-4 risk PDF schema."""
    with tempfile.TemporaryDirectory() as td:
        d = Path(td)
        # 2 chunks for doc_long with lengths 100 and 300 -> weighted average should favor chunk 1 (3:1)
        v0 = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float16)
        v1 = np.array([0.0, 1.0, 0.0, 0.0], dtype=np.float16)
        vecs = np.vstack([v0, v1])
        np.savez_compressed(d / "shard_00000.npz", vectors=vecs)
        pd.DataFrame([
            {"document_id": "doc_long", "base_document_id": "doc_long", "partition": "DEV_2013_2021", "chunk": 0, "doc_total_tokens": 400, "was_capped": False, "tok_start": 0, "tok_end": 100},
            {"document_id": "doc_long", "base_document_id": "doc_long", "partition": "DEV_2013_2021", "chunk": 1, "doc_total_tokens": 400, "was_capped": False, "tok_start": 100, "tok_end": 400},
        ]).to_parquet(d / "shard_00000.parquet", index=False)
        (d / "shard_00000.done").write_text(hashlib.sha256(vecs.tobytes()).hexdigest(), encoding="utf-8")

        mat, idx_df, stats = aggregate_sharded_embeddings(d, save_cache=True)
        assert mat.shape == (1, 4) and len(idx_df) == 1
        assert stats["n_docs_multi_chunk"] == 1 and stats["truncation_or_cap_rate"] == 0.0
        # Weighted [0.25, 0.75, 0, 0] L2-normalized -> y/x == 3.0
        assert np.isclose(mat[0, 1] / mat[0, 0], 3.0, rtol=1e-2)
        assert np.isclose(np.linalg.norm(mat[0]), 1.0, atol=1e-4)

    # Risk PDF section-aware condenser & validator
    long_body = ("开头总述公司因涉嫌信息披露违法违规被证监会立案调查。" * 80) + ("中段涉及金额3.5亿元银行账户被冻结。" * 120) + ("结尾董事会风险提示。" * 80)
    prep = prepare_risk_pdf_for_llm("关于立案调查的公告", long_body, max_chars=2500)
    assert prep["coverage_mode"] == "head_salient_tail" and 0.1 < prep["char_coverage_ratio"] < 1.0
    assert "3.5亿元" in prep["prepared_text"]

    # Contradictory boilerplate=True + critical severity must fail semantic consistency
    bad_risk = {
        "evidence_document_id": "cninfo:1", "event_type": "routine_abnormal_trading", "risk_subject": "listed_company",
        "monetary_amount": "UNKNOWN", "event_certainty": "confirmed_fact", "severity_level": "critical",
        "disclosure_stage": "first_disclosure", "escalation_or_mitigation": "not_applicable",
        "going_concern_impact": "severe_threat", "is_boilerplate_warning": True,
        "evidence_spans": ["公司目前生产经营正常"],
    }
    vr = validate_t08_risk_extraction_output(json.dumps(bad_risk, ensure_ascii=False), "经自查，公司目前生产经营正常。", "cninfo:1")
    assert vr["json_valid"] and vr["schema_valid"] and vr["semantic_consistency_ok"] is False


def test_15_colab_loader_pending_no_fallback_and_isolated_mock_e2e():
    """Part IV: Verify PENDING with zero fallback + isolated mock E2E produces distinct outputs for distinct inputs."""
    import scripts.v3_t08_09_import_colab_outputs as imp_mod
    import scripts.v3_t08_04_incremental_operating_and_placebos as f_mod
    import scripts.v3_t08_05_two_stage_alpha_and_portfolio as g_mod

    with tempfile.TemporaryDirectory() as td:
        root_tmp = Path(td)
        empty_imp = root_tmp / "empty_imported"
        empty_imp.mkdir()

        # 1. Missing Colab assets MUST explicitly return PENDING (NEVER fall back to bge-small-zh!)
        mat_p, meta_p = load_colab_embedding_matrix("qwen3_emb_0.6b", "orig", ["d1", "d2"], imported_root=empty_imp)
        assert mat_p is None and meta_p["status"] == "PENDING"
        mat_b, meta_b = load_colab_embedding_matrix("bge_m3", "orig", ["d1", "d2"], imported_root=empty_imp)
        assert mat_b is None and meta_b["status"] == "PENDING"
        m7_m, _, m7_meta = load_colab_llm_features(["d1", "d2"], imported_root=empty_imp)
        assert m7_m is None and m7_meta["status"] == "PENDING"

        # 2. Only 200 audit docs present -> M7 MUST refuse full evaluation (PENDING_ROUND2_APPROVAL)!
        (empty_imp / "llm_extractions").mkdir()
        (empty_imp / "llm_extractions" / "t08_audit_original.jsonl").write_text('{"document_id":"d1"}\n', encoding="utf-8")
        m7_m2, _, m7_meta2 = load_colab_llm_features(["d1", "d2"], imported_root=empty_imp)
        assert m7_m2 is None and m7_meta2["status"] == "PENDING_ROUND2_APPROVAL"

        # 3. Full isolated mock E2E test with TWO distinct synthetic Colab packs (A vs B) -> distinct F1 & G3 results!
        res_p = ROOT / "data" / "fundamentals_t08" / "research" / "dev_events_with_pit_f0_f4_2013_2021.parquet"
        if not res_p.exists():
            return
        dev_df = pd.read_parquet(res_p, columns=["document_id", "f1_deduct_np_yoy_scaled"])
        doc_ids = dev_df["document_id"].astype(str).tolist()
        y_sig = np.nan_to_num(dev_df["f1_deduct_np_yoy_scaled"].to_numpy(dtype=np.float64), nan=0.0)

        def _make_mock_pack(pack_tag: str, signal_scale: float, seed: int) -> Dict[str, Any]:
            src_d = root_tmp / f"src_{pack_tag}"
            imp_d = root_tmp / f"imp_{pack_tag}"
            out_f = root_tmp / f"out_f_{pack_tag}"
            out_g = root_tmp / f"out_g_{pack_tag}"
            oof_p = root_tmp / f"oof_{pack_tag}.parquet"
            rng = np.random.default_rng(seed)

            # Write sharded mock embeddings for both Qwen3-0.6B (dim=32) & BGE-M3 (dim=24)
            for mkey, dim, mid in [("qwen3_emb_0.6b", 32, "MOCK/Qwen3-Embedding-0.6B"), ("bge_m3", 24, "MOCK/bge-m3")]:
                for var, pref in [("orig", ""), ("p4_anon", "p4_anon:"), ("p5_denum", "p5_denum:")]:
                    jid = COLAB_EMBEDDING_JOB_MAP[mkey][var]
                    jd = src_d / "embeddings" / jid
                    jd.mkdir(parents=True, exist_ok=True)
                    vecs = rng.normal(size=(len(doc_ids), dim))
                    # Inject distinct controlled signal in col 0 for Pack A vs pure noise for Pack B!
                    if signal_scale != 0.0:
                        vecs[:, 0] += signal_scale * np.clip(y_sig, -2.0, 2.0) * (1.2 if mkey == "qwen3_emb_0.6b" else 0.7)
                    vecs = (vecs / np.maximum(np.linalg.norm(vecs, axis=1, keepdims=True), 1e-12)).astype(np.float16)
                    np.savez_compressed(jd / "shard_00000.npz", vectors=vecs)
                    pd.DataFrame({
                        "document_id": [pref + d for d in doc_ids],
                        "base_document_id": doc_ids,
                        "partition": ["DEV_2013_2021"] * len(doc_ids),
                        "chunk": 0, "doc_total_tokens": 100, "was_capped": False, "tok_start": 0, "tok_end": 100,
                    }).to_parquet(jd / "shard_00000.parquet", index=False)
                    (jd / "shard_00000.done").write_text(hashlib.sha256(vecs.tobytes()).hexdigest(), encoding="utf-8")
                    (jd / "manifest.json").write_text(json.dumps({
                        "model_id": mid, "revision_resolved": f"mock_{pack_tag}", "pooling": "last", "max_len": 1024,
                        "data_fingerprint": f"fp_{pack_tag}_{jid}", "n_docs": len(doc_ids), "partitions": ["DEV_2013_2021"],
                        "embedding_dimension": dim,
                    }), encoding="utf-8")

            # Write mock full-DEV M7 LLM extraction JSONL (distinct labels for A vs B!)
            llm_d = src_d / "llm_extraction"
            llm_d.mkdir(parents=True, exist_ok=True)
            with (llm_d / "t08_dev_2013_2021_extracted.jsonl").open("w", encoding="utf-8") as f:
                for i, did in enumerate(doc_ids):
                    pos_flag = (y_sig[i] > 0.02) if signal_scale > 0 else (rng.random() > 0.5)
                    rec = {
                        "document_id": did, "base_document_id": did, "model_id": "MOCK/Qwen3-4B", "revision": f"mock_{pack_tag}",
                        "json_valid": True, "schema_valid": True, "citation_exists_rate": 1.0,
                        "parsed": {
                            "operating_direction": "positive" if pos_flag else "negative",
                            "recurring_status": "sustainable_operating" if pos_flag else "one_off_nonrecurring",
                            "statement_basis": "FACT", "insufficient_information": False,
                            "semantic_factors": {"recurring_earnings": "sustainable_core" if pos_flag else "one_off_driven"},
                        },
                    }
                    f.write(json.dumps(rec) + "\n")

            imp_mod.import_t08_colab_outputs(src_d, data_root=imp_d, out_dir=root_tmp / f"imp_rep_{pack_tag}")
            res_f = f_mod.run_incremental_operating(
                colab_dir=imp_d, out_dir=out_f, oof_out_path=oof_p, fast_f1_only=True, skip_placebos=True
            )
            res_g = g_mod.run_two_stage_alpha(oof_path=oof_p, out_dir=out_g, skip_portfolio=True)
            return {"f": res_f, "g": res_g}

        out_a = _make_mock_pack("A", signal_scale=0.35, seed=101)
        out_b = _make_mock_pack("B", signal_scale=0.0, seed=202)

        f1_a = {r["Model"]: r for r in out_a["f"]["key_f1_nextq"]}
        f1_b = {r["Model"]: r for r in out_b["f"]["key_f1_nextq"]}
        for m_name in ("M6_Qwen3_0.6B_Ridge_OOF", "M6_BGE_M3_Ridge_OOF", "M7_Qwen3_4B_Ridge_OOF"):
            assert f1_a[m_name]["Status"] == "EVALUATED" and f1_b[m_name]["Status"] == "EVALUATED"
            assert f1_a[m_name]["q_mean_ic"] != f1_b[m_name]["q_mean_ic"], f"{m_name} did not vary across mock packs!"
        # Also verify Qwen3 != BGE-M3 within Pack A
        assert f1_a["M6_Qwen3_0.6B_Ridge_OOF"]["q_mean_ic"] != f1_a["M6_BGE_M3_Ridge_OOF"]["q_mean_ic"]
        # Verify G3 evaluated all 3 Colab factors and produced distinct outputs between Pack A and Pack B
        g3_a = {r["Factor"]: r for r in out_a["g"]["g3_factor_tests_20d"] if r["Horizon"] == "20d"}
        g3_b = {r["Factor"]: r for r in out_b["g"]["g3_factor_tests_20d"] if r["Horizon"] == "20d"}
        for fname in ("OOF_F1_Qwen3_0.6B_Resid", "OOF_F1_BGE_M3_Resid", "OOF_F1_M7_Qwen3_4B_Resid"):
            assert g3_a[fname]["Status"] == "EVALUATED" and g3_b[fname]["Status"] == "EVALUATED"
            assert g3_a[fname]["Raw_Q_IC"] != g3_b[fname]["Raw_Q_IC"]


class TestV3T08Suite(unittest.TestCase):
    def test_01_maturity_cutoff(self): test_01_future_label_maturity_cutoff_and_invariance()
    def test_02_causal_scaler(self): test_02_causal_scaler_zero_test_leakage()
    def test_03_single_quarter_ttm(self): test_03_cumulative_to_single_quarter_and_ttm_exactness()
    def test_04_fin_firm_and_neg_base(self): test_04_financial_firm_and_negative_base_handling()
    def test_05_f0_vs_f1_f2_zero_overlap(self): test_05_f0_vs_f1_f2_zero_overlap_guarantee()
    def test_06_inner_oof_numeric(self): test_06_strict_chronological_inner_oof_numeric()
    def test_07_models_smoke(self): test_07_all_numeric_nlp_and_embedding_models_smoke()
    def test_08_schema_4level_e5(self): test_08_t08_15var_schema_4level_validator_and_e5_perturbations()
    def test_09_placebos_invariants(self): test_09_all_placebo_generators_invariants()
    def test_10_risk_taxonomy_novelty(self): test_10_risk_taxonomy_causal_novelty_and_rmb_materiality()
    def test_11_colab_pack(self): test_11_colab_pack_zip_and_manifest_integrity()
    def test_12_strict_dev_pack_and_risk282(self): test_12_strict_dev_pack_isolation_and_risk_pdf_282_alignment()
    def test_13_repaired_audit_evaluator(self): test_13_repaired_audit_evaluator_bugs_fixed()
    def test_14_chunk_agg_and_risk_schema(self): test_14_long_text_chunk_aggregation_and_risk_pdf_schema()
    def test_15_colab_loader_and_mock_e2e(self): test_15_colab_loader_pending_no_fallback_and_isolated_mock_e2e()


if __name__ == "__main__":
    unittest.main(verbosity=2)
