"""TS-T09-A: Independent Audit & Complete Remediation of TS-T08 Research Validity Defects.

Covers all 4 mandatory TS-T09-A items:
  A1. Fix risk label maturity leakage in `v3_t08_10_eval_risk_embeddings_and_llm.py`:
      - Compute exact trading-calendar `label_available_at_ex20 = cal[t0 + 20]` and
        `label_available_at_avoid20 = cal[t_first_sell + 20]` (NEVER calendar-day approximations!).
      - Enforce `label_available_at <= training_cutoff` (`f"{yr-1}-12-31"`) across every fold,
        plus audit exact leaked rows across cross-year notices, suspensions, consecutive limit-downs,
        long lock-ups, and end-of-period truncation.
  A2. Fix same-sample benchmark alignment & tie-safe metrics:
      - Unify training history, test years (`2016-2021`), valid announcements, available labels,
        and stock universe across Rule baselines and Embedding models.
      - Explicitly save common sample IDs (`a2_common_sample_ids.csv`) and replace broken
        mergesort tie-order AUC with exact Mann-Whitney U ROC-AUC & unique-threshold PR-AUC.
  A3. Independently recompute T08 matched-282 risk embedding study over unified `2016-2021`:
      - Yearly breakdown (explicitly auditing 2018 concentration!), Leave-One-Year-Out (LOYO),
        firm-clustered CI, 3-month time-block bootstrap CI, repeat-event ICC, paired AUC diff & CI,
        PR-AUC, base rates, high-risk Precision/Recall, and analytical MDE/power.
  A4. Audit & fix portfolio risk-handling semantics (`turnover_opt.py`):
      - Quantify exact legacy `G5` target-weight restoration bug (triggered risk pairs with
        target `w > 0`, `> 10bp`, max `w`) while preserving legacy `G5` (`P1`) bit-for-bit.
      - Benchmark all 6 explicit risk modes (`SOFT_PENALTY`, `NO_NEW_BUY`, `NO_WEIGHT_INCREASE`,
        `GRADUAL_EXIT`, `HARD_EXCLUDE`, `FORCED_EXIT_WHEN_TRADABLE`) on DEV (`2013-2021`) AND
        WF (`2016-2021`) with post-optimization zero-weight verification & conflict logging!
"""

from __future__ import annotations

from datetime import datetime
import json
from pathlib import Path
import sys
import time
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from tscs_alpha.v2.backtest import get_oos_rebalance_indices_v2, run_v2_backtest
from tscs_alpha.v2.config import V2ResearchConfig
from tscs_alpha.v2.panel import load_v2_panel
from tscs_alpha.v3.evaluation.protocol import full_portfolio_metrics, paired_strategy_comparison
from tscs_alpha.v3.paths import (
    panel_13y_path,
    scores_a1_13y_path,
    t08_colab_imported_dir,
    t08_colab_upload_dev_dir,
    t08_out_dir,
    t09_out_dir,
)
from tscs_alpha.v3.portfolio.turnover_opt import make_t07_portfolio_weight_fn
from tscs_alpha.v3.risk_evaluation import (
    auc_mde_power,
    bootstrap_auc_ci,
    evaluate_binary_risk_metrics,
    leave_one_year_out_auc,
    paired_auc_diff_bootstrap,
    repeat_event_icc,
    tie_safe_pr_auc,
    tie_safe_roc_auc,
)
from tscs_alpha.v3.risk_events import (
    compute_exact_label_maturity,
    strict_mature_train_mask,
)
from tscs_alpha.v3.semantic_models.colab_loader import load_colab_embedding_matrix
from tscs_alpha.v3.semantic_models.models import CausalEmbeddingRegressor

DEV_START = "2013-01-01"
DEV_END = "2021-12-31"
WF_START = "2016-01-01"
WF_END = "2021-12-31"


def attach_exact_label_maturity(rk: pd.DataFrame, cal_dates: List[str]) -> pd.DataFrame:
    """Attach exact trading-calendar label_available_at for 5/10/20/60td raw and avoidable horizons."""
    df = rk.copy()
    df["pub_year"] = df["pub_date"].astype(str).str[:4].astype(int)
    for h in (5, 10, 20, 60):
        raw_av = []
        avoid_av = []
        for row in df.itertuples(index=False):
            m = compute_exact_label_maturity(cal_dates, int(row.t0), int(row.t_first_sell), horizon=h, sample_end_date=DEV_END)
            raw_av.append(m["label_available_at_raw"])
            avoid_av.append(m["label_available_at_avoid"])
        df[f"label_available_at_ex{h}d"] = raw_av
        df[f"label_available_at_avoid{h}d"] = avoid_av
    return df


def run_a1_a2_a3_risk_remediation(panel, out_dir: Path) -> Dict[str, Any]:
    """Re-verify T08 matched-282 and full-4256 risk study with strict maturity, tie-safe AUC, LOYO & CIs."""
    cal_list = np.asarray(panel.cal_dates).astype(str).tolist()
    rk_full = pd.read_parquet(t08_out_dir("risk_research") / "h1_dev_risk_events_full.parquet")
    rk_full = attach_exact_label_maturity(rk_full, cal_list)

    # Save maturity-enriched copy in T09 outputs (NEVER overwrite T08 original parquet!)
    rk_full.to_parquet(out_dir / "a1_dev_risk_events_with_maturity.parquet", index=False)

    # 1. Exact A1 Leak Quantification across ALL 4,256 DEV events AND matched-282 PDFs
    m282_path = t08_colab_upload_dev_dir() / "dev_risk_matched282_body_only.jsonl"
    m282_docs = [json.loads(l) for l in m282_path.read_text(encoding="utf-8").splitlines() if l.strip()]
    m282_ids = [str(d["document_id"]) for d in m282_docs]
    sub = rk_full.set_index("document_id").loc[m282_ids].reset_index()

    leak_rows = []
    for scope_name, df_s in [("All_DEV_4256", rk_full), ("Matched_282_PDFs", sub)]:
        for yr in range(2016, 2022):
            cutoff = f"{yr - 1}-12-31"
            y_ex20 = np.where(df_s["ex_20d"].notna(), (df_s["ex_20d"] <= -0.15).astype(float), np.nan)
            y_av20 = np.where(df_s["avoidable_ex_20d"].notna(), (df_s["avoidable_ex_20d"] <= -0.15).astype(float), np.nan)

            old_tr_ex = (df_s["pub_year"].to_numpy() < yr) & np.isfinite(y_ex20)
            new_tr_ex = strict_mature_train_mask(df_s["label_available_at_ex20d"].tolist(), cutoff, y_ex20)
            old_tr_av = (df_s["pub_year"].to_numpy() < yr) & np.isfinite(y_av20)
            new_tr_av = strict_mature_train_mask(df_s["label_available_at_avoid20d"].tolist(), cutoff, y_av20)

            leaked_ex = old_tr_ex & (~new_tr_ex)
            leaked_av = old_tr_av & (~new_tr_av)
            locked_extra = leaked_av & (~leaked_ex)
            leak_rows.append({
                "Scope": scope_name,
                "Test_Year": yr,
                "Train_Cutoff": cutoff,
                "Old_Train_Ex20": int(old_tr_ex.sum()),
                "Clean_Train_Ex20": int(new_tr_ex.sum()),
                "Leaked_CrossYear_Ex20": int(leaked_ex.sum()),
                "Old_Train_Avoid20": int(old_tr_av.sum()),
                "Clean_Train_Avoid20": int(new_tr_av.sum()),
                "Leaked_CrossYear_Avoid20": int(leaked_av.sum()),
                "Extra_Lockup_Delay_Leaks": int(locked_extra.sum()),
            })
    df_leak = pd.DataFrame(leak_rows)
    df_leak.to_csv(out_dir / "a1_label_maturity_leak_audit.csv", index=False)

    # 2. Unified 2016-2021 Walk-Forward Re-Evaluation on Matched-282 with Strict Label Maturity
    imp_root = t08_colab_imported_dir()
    y_mat = sub["is_material_risk"].astype(float).to_numpy()
    y_ex20 = np.where(sub["ex_20d"].notna(), (sub["ex_20d"] <= -0.15).astype(float), np.nan)
    y_av20 = np.where(sub["avoidable_ex_20d"].notna(), (sub["avoidable_ex_20d"] <= -0.15).astype(float), np.nan)
    yrs = sub["pub_year"].to_numpy(dtype=int)
    av_ex20 = sub["label_available_at_ex20d"].tolist()
    av_av20 = sub["label_available_at_avoid20d"].tolist()

    # For material risk label (contemporaneous at pub_date), maturity is pub_date itself
    av_mat = sub["pub_date"].astype(str).tolist()

    def _strict_wf_predict(
        X: np.ndarray,
        y: np.ndarray,
        label_avail: List[str],
        alpha: float = 60.0,
        min_train: int = 30,
    ) -> np.ndarray:
        oof = np.full(len(y), np.nan, dtype=np.float64)
        for yr in range(2016, 2022):
            cutoff = f"{yr - 1}-12-31"
            tr = strict_mature_train_mask(label_avail, cutoff, y)
            te = (yrs == yr) & np.isfinite(y)
            if int(tr.sum()) < min_train or int(te.sum()) < 1 or len(np.unique(y[tr])) < 2:
                continue
            reg = CausalEmbeddingRegressor(method="ridge", alpha=alpha).fit(X[tr], y[tr])
            oof[te] = reg.predict(X[te])
        return oof

    # Load all 6 embedding matrices on matched-282
    preds_ex20: Dict[str, np.ndarray] = {}
    preds_av20: Dict[str, np.ndarray] = {}
    preds_mat: Dict[str, np.ndarray] = {}
    emb_status: Dict[str, Any] = {}

    # Rules (defined on all 2016-2021 valid rows)
    wf_mask_ex20 = (yrs >= 2016) & (yrs <= 2021) & np.isfinite(y_ex20)
    wf_mask_av20 = (yrs >= 2016) & (yrs <= 2021) & np.isfinite(y_av20)
    wf_mask_mat = (yrs >= 2016) & (yrs <= 2021) & np.isfinite(y_mat)

    for rname, col in [
        ("Rule_Title_Novelty", "severity_title_novelty"),
        ("Rule_PDF_Enriched", "severity_pdf_enriched"),
    ]:
        s_vec = sub[col].to_numpy(dtype=np.float64)
        preds_ex20[rname] = np.where(wf_mask_ex20, s_vec, np.nan)
        preds_av20[rname] = np.where(wf_mask_av20, s_vec, np.nan)
        preds_mat[rname] = np.where(wf_mask_mat, s_vec, np.nan)

    for mkey, mlabel in [("qwen3_emb_0.6b", "Qwen3_Emb_0.6B"), ("bge_m3", "BGE_M3")]:
        for variant, vtag in [
            ("risk_matched282_title", "Title"),
            ("risk_matched282_body", "Body"),
            ("risk_matched282_title_body", "Title_Body"),
        ]:
            key = f"{mlabel}_{vtag}"
            mat, meta = load_colab_embedding_matrix(mkey, variant, m282_ids, imported_root=imp_root)
            emb_status[key] = {k: v for k, v in meta.items() if k != "matched_mask"}
            if mat is None:
                continue
            preds_ex20[key] = _strict_wf_predict(mat, y_ex20, av_ex20, alpha=60.0)
            preds_av20[key] = _strict_wf_predict(mat, y_av20, av_av20, alpha=60.0)
            preds_mat[key] = _strict_wf_predict(mat, y_mat, av_mat, alpha=60.0)

    # Exact A2 Common Sample Masks across ALL evaluated models!
    common_ex20 = wf_mask_ex20.copy()
    for s in preds_ex20.values():
        common_ex20 &= np.isfinite(s)
    common_av20 = wf_mask_av20.copy()
    for s in preds_av20.values():
        common_av20 &= np.isfinite(s)

    # Save exact A2 common sample IDs explicitly!
    common_df = sub.loc[common_ex20 | common_av20, [
        "document_id", "security_id", "stock_code", "pub_date", "pub_year",
        "first_tradable_at", "primary_category", "is_material_risk", "novelty_status",
        "ex_20d", "avoidable_ex_20d", "label_available_at_ex20d", "label_available_at_avoid20d",
    ]].copy()
    common_df["in_common_ex20"] = common_ex20[common_df.index]
    common_df["in_common_avoid20"] = common_av20[common_df.index]
    common_df.to_csv(out_dir / "a2_common_sample_ids.csv", index=False)

    # Evaluate every model on exact common sample + firm-cluster CI + time-block CI
    firms_all = sub["security_id"].to_numpy()
    dates_all = sub["pub_date"].astype(str).to_numpy()

    eval_rows = []
    for target_name, y_vec, p_map, cmask in [
        ("Ex20_Tail15", y_ex20, preds_ex20, common_ex20),
        ("Avoidable20_Tail15", y_av20, preds_av20, common_av20),
        ("Material_Risk_Label", y_mat, preds_mat, wf_mask_mat),
    ]:
        for mname, s_vec in p_map.items():
            # Common-sample metrics
            met = evaluate_binary_risk_metrics(y_vec[cmask], s_vec[cmask])
            ci_firm = bootstrap_auc_ci(
                y_vec[cmask], s_vec[cmask], clusters=firms_all[cmask],
                mode="firm_cluster", n_boot=1000, seed=42
            )
            ci_blk = bootstrap_auc_ci(
                y_vec[cmask], s_vec[cmask], dates=dates_all[cmask],
                mode="time_block", block_size_months=3, n_boot=1000, seed=43
            )
            # Also report full-coverage metrics (in case any model has different coverage)
            met_full = evaluate_binary_risk_metrics(y_vec, s_vec)
            eval_rows.append({
                "Target": target_name,
                "Model": mname,
                "N_Common": met["n"],
                "Pos_Common": met["pos"],
                "Base_Rate": met["base_rate"],
                "ROC_AUC": met["roc_auc"],
                "FirmBoot_CI_Lo": ci_firm.get("roc_ci_lo"),
                "FirmBoot_CI_Hi": ci_firm.get("roc_ci_hi"),
                "BlockBoot_CI_Lo": ci_blk.get("roc_ci_lo"),
                "BlockBoot_CI_Hi": ci_blk.get("roc_ci_hi"),
                "PR_AUC": met["pr_auc"],
                "Prec_Top10": met["prec_top10"],
                "Rec_Top10": met["rec_top10"],
                "Prec_Top20": met["prec_top20"],
                "Rec_Top20": met["rec_top20"],
                "Full_Cov_N": met_full["n"],
                "Full_Cov_ROC": met_full["roc_auc"],
            })
    df_eval = pd.DataFrame(eval_rows)
    df_eval.to_csv(out_dir / "a3_recomputed_matched282_metrics.csv", index=False)

    # 3. Paired Comparisons (Title+Body vs Title, Body vs Title, Emb vs Rules) with Firm-Cluster & Time-Block CIs
    pair_specs = [
        ("Qwen3_TitleBody_vs_Title", "Qwen3_Emb_0.6B_Title_Body", "Qwen3_Emb_0.6B_Title"),
        ("Qwen3_Body_vs_Title", "Qwen3_Emb_0.6B_Body", "Qwen3_Emb_0.6B_Title"),
        ("BGEM3_TitleBody_vs_Title", "BGE_M3_Title_Body", "BGE_M3_Title"),
        ("BGEM3_Body_vs_Title", "BGE_M3_Body", "BGE_M3_Title"),
        ("Qwen3_TitleBody_vs_RuleTitle", "Qwen3_Emb_0.6B_Title_Body", "Rule_Title_Novelty"),
        ("Qwen3_TitleBody_vs_RulePDF", "Qwen3_Emb_0.6B_Title_Body", "Rule_PDF_Enriched"),
        ("BGEM3_TitleBody_vs_RuleTitle", "BGE_M3_Title_Body", "Rule_Title_Novelty"),
        ("BGEM3_TitleBody_vs_RulePDF", "BGE_M3_Title_Body", "Rule_PDF_Enriched"),
    ]
    pair_rows = []
    for target_name, y_vec, p_map, cmask in [
        ("Ex20_Tail15", y_ex20, preds_ex20, common_ex20),
        ("Avoidable20_Tail15", y_av20, preds_av20, common_av20),
    ]:
        for pname, ma, mb in pair_specs:
            if ma not in p_map or mb not in p_map:
                continue
            pf = paired_auc_diff_bootstrap(
                y_vec[cmask], p_map[ma][cmask], p_map[mb][cmask],
                clusters=firms_all[cmask], mode="firm_cluster", n_boot=1000, seed=101
            )
            pb = paired_auc_diff_bootstrap(
                y_vec[cmask], p_map[ma][cmask], p_map[mb][cmask],
                dates=dates_all[cmask], mode="time_block", block_size_months=3, n_boot=1000, seed=102
            )
            pair_rows.append({
                "Target": target_name,
                "Comparison": pname,
                "N_Common": pf["n_common"],
                "Pos": pf["n_pos"],
                "AUC_A": pf["auc_a"],
                "AUC_B": pf["auc_b"],
                "Diff_ROC": pf["diff_roc"],
                "Firm_CI_Lo": pf["roc_diff_ci_lo"],
                "Firm_CI_Hi": pf["roc_diff_ci_hi"],
                "Firm_p": pf["p_two_sided"],
                "Block_CI_Lo": pb["roc_diff_ci_lo"],
                "Block_CI_Hi": pb["roc_diff_ci_hi"],
                "Block_p": pb["p_two_sided"],
                "Diff_PR": pf["diff_pr"],
            })
    df_pairs = pd.DataFrame(pair_rows)
    df_pairs.to_csv(out_dir / "a3_paired_auc_comparisons.csv", index=False)

    # 4. Yearly Concentration (2018 Audit!), LOYO, Repeat-Event ICC & MDE Power
    loyo_frames = []
    for target_name, y_vec, p_map, cmask in [
        ("Ex20_Tail15", y_ex20, preds_ex20, common_ex20),
        ("Avoidable20_Tail15", y_av20, preds_av20, common_av20),
    ]:
        for mname in ["Rule_Title_Novelty", "Rule_PDF_Enriched", "Qwen3_Emb_0.6B_Title", "Qwen3_Emb_0.6B_Title_Body", "BGE_M3_Title", "BGE_M3_Title_Body"]:
            if mname not in p_map:
                continue
            ly = leave_one_year_out_auc(y_vec[cmask], p_map[mname][cmask], yrs[cmask])
            ly.insert(0, "Model", mname)
            ly.insert(0, "Target", target_name)
            loyo_frames.append(ly)
    df_loyo = pd.concat(loyo_frames, ignore_index=True) if loyo_frames else pd.DataFrame()
    df_loyo.to_csv(out_dir / "a3_yearly_and_loyo_stability.csv", index=False)

    # Concentration & Repeat-Event ICC diagnostics
    sub_c = sub.loc[common_ex20].copy()
    yr_dist = sub_c.groupby("pub_year").agg(
        n_events=("document_id", "size"),
        n_firms=("security_id", "nunique"),
        pos_ex20=("ex_20d", lambda s: int((s <= -0.15).sum())),
        pos_avoid20=("avoidable_ex_20d", lambda s: int((s <= -0.15).sum())),
    ).reset_index()
    yr_dist.to_csv(out_dir / "a3_sample_year_concentration.csv", index=False)

    icc_ex20 = repeat_event_icc((sub_c["ex_20d"] <= -0.15).astype(float).to_numpy(), sub_c["security_id"].to_numpy())
    icc_ret = repeat_event_icc(sub_c["ex_20d"].to_numpy(), sub_c["security_id"].to_numpy())
    n_pos_c = int((sub_c["ex_20d"] <= -0.15).sum())
    n_neg_c = int(len(sub_c) - n_pos_c)
    mde_ex20 = auc_mde_power(n_pos_c, n_neg_c, baseline_auc=0.60, paired_corr=0.50)

    n_2018_ev = int((sub_c["pub_year"] == 2018).sum())
    n_2018_pos = int(((sub_c["pub_year"] == 2018) & (sub_c["ex_20d"] <= -0.15)).sum())

    # 5. Also diagnose tie-bug magnitude on legacy T08 vs tie-safe AUC on Rule_Title_Novelty
    legacy_order = np.argsort(-preds_ex20["Rule_Title_Novelty"][common_ex20], kind="mergesort")
    yo_leg = y_ex20[common_ex20][legacy_order]
    tp_leg = np.cumsum(yo_leg)
    fp_leg = np.cumsum(1.0 - yo_leg)
    legacy_mergesort_auc = float(np.trapezoid(
        np.concatenate([[0.0], tp_leg / max(float(yo_leg.sum()), 1.0)]),
        np.concatenate([[0.0], fp_leg / max(float(len(yo_leg) - yo_leg.sum()), 1.0)]),
    ))
    tiesafe_rule_auc = tie_safe_roc_auc(y_ex20[common_ex20], preds_ex20["Rule_Title_Novelty"][common_ex20])

    # Also evaluate full-4256 titles with strict maturity & tie-safe AUC
    full_rows = []
    y_ex20_all = np.where(rk_full["ex_20d"].notna(), (rk_full["ex_20d"] <= -0.15).astype(float), np.nan)
    y_av20_all = np.where(rk_full["avoidable_ex_20d"].notna(), (rk_full["avoidable_ex_20d"] <= -0.15).astype(float), np.nan)
    yrs_all = rk_full["pub_year"].to_numpy(dtype=int)
    av_ex20_all = rk_full["label_available_at_ex20d"].tolist()
    av_av20_all = rk_full["label_available_at_avoid20d"].tolist()
    all_ids = rk_full["document_id"].astype(str).tolist()
    wf_all_ex = (yrs_all >= 2016) & (yrs_all <= 2021) & np.isfinite(y_ex20_all)
    wf_all_av = (yrs_all >= 2016) & (yrs_all <= 2021) & np.isfinite(y_av20_all)

    full_ex_map: Dict[str, np.ndarray] = {
        "Rule_Title_Novelty": np.where(wf_all_ex, rk_full["severity_title_novelty"].to_numpy(dtype=np.float64), np.nan),
        "Rule_PDF_Enriched": np.where(wf_all_ex, rk_full["severity_pdf_enriched"].to_numpy(dtype=np.float64), np.nan),
    }
    full_av_map: Dict[str, np.ndarray] = {
        "Rule_Title_Novelty": np.where(wf_all_av, rk_full["severity_title_novelty"].to_numpy(dtype=np.float64), np.nan),
        "Rule_PDF_Enriched": np.where(wf_all_av, rk_full["severity_pdf_enriched"].to_numpy(dtype=np.float64), np.nan),
    }
    for mkey, mlabel in [("qwen3_emb_0.6b", "Qwen3_Emb_0.6B_AllTitles"), ("bge_m3", "BGE_M3_AllTitles")]:
        mat_all, _ = load_colab_embedding_matrix(mkey, "risk_titles_all", all_ids, imported_root=imp_root)
        if mat_all is None:
            continue
        oof_e = np.full(len(rk_full), np.nan)
        oof_a = np.full(len(rk_full), np.nan)
        for yr in range(2016, 2022):
            cut = f"{yr - 1}-12-31"
            tr_e = strict_mature_train_mask(av_ex20_all, cut, y_ex20_all)
            te_e = (yrs_all == yr) & np.isfinite(y_ex20_all)
            if tr_e.sum() >= 100 and te_e.sum() >= 10:
                oof_e[te_e] = CausalEmbeddingRegressor(method="ridge", alpha=100.0).fit(mat_all[tr_e], y_ex20_all[tr_e]).predict(mat_all[te_e])
            tr_a = strict_mature_train_mask(av_av20_all, cut, y_av20_all)
            te_a = (yrs_all == yr) & np.isfinite(y_av20_all)
            if tr_a.sum() >= 100 and te_a.sum() >= 10:
                oof_a[te_a] = CausalEmbeddingRegressor(method="ridge", alpha=100.0).fit(mat_all[tr_a], y_av20_all[tr_a]).predict(mat_all[te_a])
        full_ex_map[mlabel] = oof_e
        full_av_map[mlabel] = oof_a

    c_all_ex = wf_all_ex.copy()
    for v in full_ex_map.values():
        c_all_ex &= np.isfinite(v)
    c_all_av = wf_all_av.copy()
    for v in full_av_map.values():
        c_all_av &= np.isfinite(v)
    for tname, yv, mp, cm in [("All4256_Ex20_Tail15", y_ex20_all, full_ex_map, c_all_ex), ("All4256_Avoid20_Tail15", y_av20_all, full_av_map, c_all_av)]:
        for mn, sv in mp.items():
            met = evaluate_binary_risk_metrics(yv[cm], sv[cm])
            full_rows.append({"Target": tname, "Model": mn, **met})
    df_all_titles = pd.DataFrame(full_rows)
    df_all_titles.to_csv(out_dir / "a3_recomputed_all4256_titles.csv", index=False)

    return {
        "common_ex20_n": int(common_ex20.sum()),
        "common_ex20_firms": int(sub_c["security_id"].nunique()),
        "common_ex20_pos": n_pos_c,
        "common_avoid20_n": int(common_av20.sum()),
        "common_avoid20_pos": int((sub.loc[common_av20, "avoidable_ex_20d"] <= -0.15).sum()),
        "year_2018_events": n_2018_ev,
        "year_2018_event_share_pct": round(100.0 * n_2018_ev / max(len(sub_c), 1), 2),
        "year_2018_pos_ex20": n_2018_pos,
        "year_2018_pos_share_pct": round(100.0 * n_2018_pos / max(n_pos_c, 1), 2),
        "tie_bug_check_rule_title_ex20": {
            "legacy_mergesort_auc": round(legacy_mergesort_auc, 4),
            "tie_safe_mannwhitney_auc": round(tiesafe_rule_auc, 4),
            "bias_delta": round(legacy_mergesort_auc - tiesafe_rule_auc, 4),
        },
        "repeat_event_icc_tail15": icc_ex20,
        "repeat_event_icc_ex20_ret": icc_ret,
        "mde_power_matched_common": mde_ex20,
        "total_leaked_rows_matched282_ex20": int(df_leak[df_leak["Scope"] == "Matched_282_PDFs"]["Leaked_CrossYear_Ex20"].sum()),
        "total_leaked_rows_all4256_ex20": int(df_leak[df_leak["Scope"] == "All_DEV_4256"]["Leaked_CrossYear_Ex20"].sum()),
        "total_leaked_rows_all4256_avoid20": int(df_leak[df_leak["Scope"] == "All_DEV_4256"]["Leaked_CrossYear_Avoid20"].sum()),
        "recomputed_metrics": df_eval.to_dict(orient="records"),
        "paired_comparisons": df_pairs.to_dict(orient="records"),
        "all4256_titles_metrics": df_all_titles.to_dict(orient="records"),
    }


def run_a4_portfolio_risk_semantics_audit(panel, scores: np.ndarray, out_dir: Path) -> Dict[str, Any]:
    """Audit legacy G5 target-weight restoration bug & benchmark all 6 explicit TS-T09-A4 risk modes."""
    rk = pd.read_parquet(t08_out_dir("risk_research") / "h1_dev_risk_events_full.parquet")
    cal = np.asarray(panel.cal_dates).astype(str)
    cal_to_idx = {d: i for i, d in enumerate(cal)}

    risk_by_sid: Dict[int, List[Tuple[int, bool, str, float]]] = {}
    for r in rk.itertuples(index=False):
        t_av = cal_to_idx.get(str(r.first_tradable_at))
        if t_av is not None:
            risk_by_sid.setdefault(int(r.sid), []).append((
                int(t_av), bool(r.is_material_risk), str(r.novelty_status), float(r.severity_pdf_enriched)
            ))

    def _triggered_sids_at_k(k: int, lookback_td: int = 20) -> List[int]:
        d_sig = int(panel.signal_cal_idx[k])
        lo_td = d_sig - int(lookback_td)
        vm = panel.valid_mask[k] & np.isfinite(scores[k])
        sids = panel.member_idx[k, np.where(vm)[0]]
        trig = []
        for s_raw in sids:
            sid = int(s_raw)
            recs = risk_by_sid.get(sid)
            if not recs:
                continue
            recent = [x for x in recs if lo_td < x[0] <= d_sig]
            if recent and any(x[1] and x[2] in ("FIRST_DISCLOSURE", "ESCALATION") for x in recent):
                trig.append(sid)
        return trig

    # 1. Legacy G5 Hook (exact bit-for-bit reproduction of T08 G5) + Target Weight Audit Wrapper!
    def _make_legacy_g5_hook(lookback_td: int = 20):
        def _hook(k, signal_date, panel_obj, slots, stock_ids, z, wb, mult, keep_mask, prev_w, state):
            d_sig = int(panel_obj.signal_cal_idx[k])
            lo_td = d_sig - int(lookback_td)
            new_mult, new_keep = mult.copy(), keep_mask.copy()
            for j, sid_raw in enumerate(stock_ids):
                recs = risk_by_sid.get(int(sid_raw))
                if not recs:
                    continue
                recent = [x for x in recs if lo_td < x[0] <= d_sig]
                if recent and any(x[1] and x[2] in ("FIRST_DISCLOSURE", "ESCALATION") for x in recent):
                    new_keep[j] = False
            return new_mult, new_keep
        return _hook

    def _make_explicit_risk_policy(action_mode: str, lookback_td: int = 20, mult_scale: float = 0.50, gradual_factor: float = 0.50):
        def _policy(k, signal_date, panel_obj, slots, stock_ids, z, wb, prev_w, state):
            d_sig = int(panel_obj.signal_cal_idx[k])
            lo_td = d_sig - int(lookback_td)
            out: Dict[int, Dict[str, Any]] = {}
            for sid_raw in stock_ids:
                sid = int(sid_raw)
                recs = risk_by_sid.get(sid)
                if not recs:
                    continue
                recent = [x for x in recs if lo_td < x[0] <= d_sig]
                if recent and any(x[1] and x[2] in ("FIRST_DISCLOSURE", "ESCALATION") for x in recent):
                    out[sid] = {
                        "action": action_mode,
                        "mult_scale": mult_scale,
                        "gradual_factor": gradual_factor,
                    }
            return out
        return _policy

    def _wrap_capture_targets(wfn, captured: List[Tuple[int, str, Dict[int, float], Dict[int, float]]]):
        def _wrapped(k, sig_date, panel_obj, prev_w, state):
            tgt = wfn(k, sig_date, panel_obj, prev_w, state)
            captured.append((int(k), str(sig_date), dict(prev_w), dict(tgt)))
            return tgt
        return _wrapped

    all_period_rows = []
    audit_summaries: Dict[str, Any] = {}

    for period_tag, years_t, s_dt, e_dt in [
        ("WF_2016_2021", tuple(range(2016, 2022)), WF_START, WF_END),
        ("DEV_2013_2021", tuple(range(2013, 2022)), DEV_START, DEV_END),
    ]:
        cfg = V2ResearchConfig(
            version_tag=f"T09-A4-{period_tag}",
            cache_path=panel_13y_path(),
            output_dir=out_dir,
            test_years=years_t,
            dev_years=years_t,
            confirm_years=(2022, 2023, 2024, 2025),
        )
        base_fn = make_t07_portfolio_weight_fn(
            scores, cfg,
            ema_alpha=0.30, hyst_buy_pct=0.65, hyst_sell_pct=0.35, ntr_rel=0.20,
            beta_method="ewma_shrunk", beta_bounds=(0.95, 1.05),
            beta_ctrl_mode="hard_qp", exact_ind_projection=True,
        )
        bt_base = run_v2_backtest(f"P0_B0_Prime_{period_tag}", panel, base_fn, cfg)
        d_arr = bt_base.dates

        mode_specs = [
            ("P0_B0_Prime_Frozen", "BASE", None, None),
            ("P1_Legacy_T08_G5_Buggy", "LEGACY_G5", _make_legacy_g5_hook(), None),
            ("A4_SOFT_PENALTY_50pct", "SOFT_PENALTY", None, _make_explicit_risk_policy("SOFT_PENALTY", mult_scale=0.50)),
            ("A4_NO_NEW_BUY", "NO_NEW_BUY", None, _make_explicit_risk_policy("NO_NEW_BUY")),
            ("A4_NO_WEIGHT_INCREASE", "NO_WEIGHT_INCREASE", None, _make_explicit_risk_policy("NO_WEIGHT_INCREASE")),
            ("A4_GRADUAL_EXIT_50pct", "GRADUAL_EXIT", None, _make_explicit_risk_policy("GRADUAL_EXIT", gradual_factor=0.50)),
            ("A4_HARD_EXCLUDE", "HARD_EXCLUDE", None, _make_explicit_risk_policy("HARD_EXCLUDE")),
            ("A4_FORCED_EXIT_WHEN_TRADABLE", "FORCED_EXIT_WHEN_TRADABLE", None, _make_explicit_risk_policy("FORCED_EXIT_WHEN_TRADABLE")),
        ]

        for mname, mode_code, chook, rhook in mode_specs:
            captured: List[Tuple[int, str, Dict[int, float], Dict[int, float]]] = []
            audit_sink: List[Dict[str, Any]] = []
            if mode_code == "BASE":
                bt = bt_base
            else:
                wfn = make_t07_portfolio_weight_fn(
                    scores, cfg,
                    ema_alpha=0.30, hyst_buy_pct=0.65, hyst_sell_pct=0.35, ntr_rel=0.20,
                    beta_method="ewma_shrunk", beta_bounds=(0.95, 1.05),
                    beta_ctrl_mode="hard_qp", exact_ind_projection=True,
                    custom_hook=chook,
                    risk_policy_hook=rhook,
                    risk_audit_sink=audit_sink,
                )
                bt = run_v2_backtest(f"{mname}_{period_tag}", panel, _wrap_capture_targets(wfn, captured), cfg)

            m = full_portfolio_metrics(d_arr, bt.nav, bt.bench_nav, s_dt, e_dt, bt.rebal_dates, bt.rebal_turnovers)
            pair = paired_strategy_comparison(d_arr, bt.nav, bt_base.nav, bt_base.bench_nav, s_dt, e_dt, n_boot=800)

            # Audit triggered pairs: target weights vs actual executed weights & unsellable lock-ups!
            n_trig = 0
            n_tgt_pos = 0
            n_tgt_gt10bp = 0
            max_tgt_w = 0.0
            n_exec_pos = 0
            n_locked_unsellable = 0
            n_conflicts = 0
            if captured:
                for (k_i, s_dt_i, prev_w_i, tgt_w_i), exec_w_i in zip(captured, bt.rebal_weights):
                    d_exec = int(panel.exec_cal_idx[k_i])
                    trig_sids = _triggered_sids_at_k(k_i)
                    for sid in trig_sids:
                        n_trig += 1
                        wt = float(tgt_w_i.get(sid, 0.0))
                        we = float(exec_w_i.get(sid, 0.0))
                        wp = float(prev_w_i.get(sid, 0.0))
                        if wt > 1e-12:
                            n_tgt_pos += 1
                        if wt > 0.0010:
                            n_tgt_gt10bp += 1
                        if wt > max_tgt_w:
                            max_tgt_w = wt
                        if we > 1e-12:
                            n_exec_pos += 1
                            if wp > 1e-12 and wt <= 1e-12 and not bool(panel.can_sell_open[d_exec, sid]):
                                n_locked_unsellable += 1
            if audit_sink:
                n_conflicts = int(sum(int(r["n_step_conflicts"]) for r in audit_sink))

            row = {
                "Period": period_tag,
                "Variant": mname,
                "Risk_Mode": mode_code,
                "Net_Excess_Ann": round(m["Ann_Excess_Geo"], 5),
                "IR": round(m["IR"], 4),
                "Alpha_Ann": round(m["CAPM_Alpha_Ann"], 5),
                "Beta": round(m["Beta"], 4),
                "TE": round(m["TE"], 5),
                "Rel_MaxDD": round(m["Rel_MaxDD"], 5),
                "Turnover_1W": round(m["Ann_OneWay_Turnover"], 4),
                "Pair_NetDiff_Ann": round(pair["arith_diff_ann"], 5),
                "Pair_IR_Diff": round(pair["ir_diff"], 4),
                "Pair_NW_t": round(pair["arith_diff_nw_t"], 3),
                "Pair_NW_p": round(pair["arith_diff_nw_p"], 4),
                "Triggered_Pairs": n_trig,
                "Target_W_Pos": n_tgt_pos,
                "Target_W_Gt10bp": n_tgt_gt10bp,
                "Max_Target_W": round(max_tgt_w, 6),
                "Actual_Exec_Pos": n_exec_pos,
                "Locked_Unsellable_Hold": n_locked_unsellable,
                "Constraint_Conflicts": n_conflicts,
            }
            all_period_rows.append(row)
            if period_tag == "DEV_2013_2021" and mode_code in ("LEGACY_G5", "HARD_EXCLUDE", "NO_NEW_BUY", "FORCED_EXIT_WHEN_TRADABLE"):
                audit_summaries[f"{period_tag}_{mode_code}"] = row
            if period_tag == "WF_2016_2021" and mode_code in ("LEGACY_G5", "HARD_EXCLUDE", "NO_NEW_BUY", "FORCED_EXIT_WHEN_TRADABLE"):
                audit_summaries[f"{period_tag}_{mode_code}"] = row

    df_a4 = pd.DataFrame(all_period_rows)
    df_a4.to_csv(out_dir / "a4_portfolio_risk_semantics_comparison.csv", index=False)
    return {
        "key_audit_snapshots": audit_summaries,
        "all_rows": df_a4.to_dict(orient="records"),
    }


def main() -> None:
    t0 = time.time()
    out_dir = t09_out_dir("remediation")
    panel = load_v2_panel(panel_13y_path())
    scores = np.load(scores_a1_13y_path())["oos_scores"]

    print("[TS-T09-A 1/2] Running A1/A2/A3 label-maturity, tie-safe AUC, LOYO & concentration audit...", flush=True)
    res_a123 = run_a1_a2_a3_risk_remediation(panel, out_dir)

    print("[TS-T09-A 2/2] Running A4 legacy G5 target-weight audit & 6 explicit risk-mode benchmarks...", flush=True)
    res_a4 = run_a4_portfolio_risk_semantics_audit(panel, scores, out_dir)

    summary = {
        "generated_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "sample_split": "DEV_ONLY (2013-2021 / WF 2016-2021; ZERO 2022-2026 touched)",
        "a1_a2_a3_risk_remediation": res_a123,
        "a4_portfolio_risk_semantics": res_a4,
        "elapsed_sec": round(time.time() - t0, 2),
    }
    (out_dir / "t09_a_remediation_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    print("\n=== A1-A3 Recomputed Matched-282 Unified 2016-2021 Metrics (Strict Maturity + Tie-Safe AUC) ===")
    df_m = pd.DataFrame(res_a123["recomputed_metrics"])
    print(df_m[df_m["Target"].isin(["Ex20_Tail15", "Avoidable20_Tail15"])][
        ["Target", "Model", "N_Common", "Pos_Common", "ROC_AUC", "FirmBoot_CI_Lo", "FirmBoot_CI_Hi", "PR_AUC", "Prec_Top20"]
    ].to_string(index=False))

    print("\n=== A3 Paired Comparisons (Firm-Cluster & 3m-Block Bootstrap) ===")
    df_p = pd.DataFrame(res_a123["paired_comparisons"])
    print(df_p[["Target", "Comparison", "AUC_A", "AUC_B", "Diff_ROC", "Firm_CI_Lo", "Firm_CI_Hi", "Firm_p", "Block_p"]].to_string(index=False))

    print("\n=== A3 Sample & 2018 Concentration Diagnostics ===")
    print(json.dumps({
        "common_ex20_n": res_a123["common_ex20_n"],
        "common_ex20_firms": res_a123["common_ex20_firms"],
        "common_ex20_pos": res_a123["common_ex20_pos"],
        "year_2018_events": res_a123["year_2018_events"],
        "year_2018_pos_ex20": res_a123["year_2018_pos_ex20"],
        "tie_bug_check": res_a123["tie_bug_check_rule_title_ex20"],
        "icc_tail15": res_a123["repeat_event_icc_tail15"],
        "mde_power": res_a123["mde_power_matched_common"],
    }, ensure_ascii=False, indent=2))

    print("\n=== A4 Portfolio Risk Semantics Audit (Legacy G5 vs 6 Explicit Modes) ===")
    df_a4 = pd.DataFrame(res_a4["all_rows"])
    print(df_a4[[
        "Period", "Variant", "Net_Excess_Ann", "IR", "Turnover_1W",
        "Triggered_Pairs", "Target_W_Pos", "Target_W_Gt10bp", "Max_Target_W", "Actual_Exec_Pos", "Locked_Unsellable_Hold"
    ]].to_string(index=False))
    print(f"\nTS-T09-A completed in {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()
